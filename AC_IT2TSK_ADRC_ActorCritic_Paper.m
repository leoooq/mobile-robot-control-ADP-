%% AC_IT2TSK_ADRC_ActorCritic_Paper.m
% Optimized actor-critic + IT2-TSK + ADRC simulation
% Publication-quality plotting version

clear; clc; close all;

%% ============================ 1) PARAMETERS ============================
P = getParams();

%% ============================ 2) PREALLOCATE ===========================
S = initStates(P);
Fv = initFIS(P.N);
Fw = initFIS(P.N);

% Critic
Wc = zeros(P.nPhi,1);
Wc_hist = zeros(P.nPhi, P.N);
phi_prev = zeros(P.nPhi,1);

%% ============================ 3) MAIN LOOP =============================
for k = 2:P.N

    % ----- Reference trajectory -----
    [S.xr(k), S.yr(k), S.theta_r(k)] = refStep( ...
        S.xr(k-1), S.yr(k-1), S.theta_r(k-1), P.Vr, P.Wr, P.T);

    % ----- Kinematic tracking controller -----
    [ex, ey, etheta, vd, wd] = kinematicController( ...
        S.xm(k-1), S.ym(k-1), S.theta_m(k-1), ...
        S.xr(k), S.yr(k), S.theta_r(k), P);

    S.ex(k) = ex;
    S.ey(k) = ey;
    S.etheta(k) = etheta;
    S.vd(k) = vd;
    S.wd(k) = wd;

    S.EX(k) = S.xr(k) - S.xm(k-1);
    S.EY(k) = S.yr(k) - S.ym(k-1);
    S.EX2(k) = ex^2;
    S.EY2(k) = ey^2;

    % ================= Linear channel =================
    ev  = vd - S.vm(k-1);
    cev = ev - S.e_v_prev;

    S.ev(k) = ev;
    S.cev(k) = cev;

    e_v  = P.kev  * ev;
    ce_v = P.kcev * cev;

    [S.u0_v(k+1), evalV] = evalIT2TSK(e_v, ce_v, Fv, k, P.kuv);

    % ESO linear
    e_eso_v = S.x1_v - S.vm(k-1);
    dx1_v = S.x2_v + P.bo * S.vdd - 2*P.w0 * e_eso_v;
    dx2_v = -(P.w0^2) * e_eso_v;
    S.x1_v = S.x1_v + dx1_v * P.T;
    S.x2_v = S.x2_v + dx2_v * P.T;
    S.vdd  = P.bu * (S.u0_v(k+1) - S.x2_v);

    S.x1v_hist(k) = S.x1_v;
    S.x2v_hist(k) = S.x2_v;
    S.vdd_hist(k) = S.vdd;

    % ================= Angular channel =================
    ew  = wd - S.wm(k-1);
    cew = ew - S.e_w_prev;

    S.ew(k) = ew;
    S.cew(k) = cew;

    e_w  = P.kew  * ew;
    ce_w = P.kcew * cew;

    [S.u0_w(k+1), evalW] = evalIT2TSK(e_w, ce_w, Fw, k, P.kuw);

    % ESO angular
    e_eso_w = S.x1_w - S.wm(k-1);
    dx1_w = S.x2_w + P.bo * S.wdd - 2*P.w0 * e_eso_w;
    dx2_w = -(P.w0^2) * e_eso_w;
    S.x1_w = S.x1_w + dx1_w * P.T;
    S.x2_w = S.x2_w + dx2_w * P.T;
    S.wdd  = P.bu * (S.u0_w(k+1) - S.x2_w);

    S.x1w_hist(k) = S.x1_w;
    S.x2w_hist(k) = S.x2_w;
    S.wdd_hist(k) = S.wdd;

    % ----- External disturbance -----
    if k >= P.distStart
        S.dv(k) = P.dvAmp;
        S.dw(k) = P.dwAmp;
    else
        S.dv(k) = 0;
        S.dw(k) = 0;
    end

    % ----- Robot dynamics -----
    vc = S.vdd;
    wc = S.wdd;

    S.vm_dot(k) = (P.k3/P.k1) * (S.wm(k-1)^2) ...
                - (P.k4/P.k1) * S.vm(k-1) ...
                + (vc/P.k1) + S.dv(k);

    S.wm_dot(k) = -(P.k5/P.k2) * (S.vm(k-1)*S.wm(k-1)) ...
                - (P.k6/P.k2) * S.wm(k-1) ...
                + (wc/P.k2) + S.dw(k);

    S.vm(k) = S.vm(k-1) + S.vm_dot(k) * P.T;
    S.wm(k) = S.wm(k-1) + S.wm_dot(k) * P.T;

    % ----- Position update -----
    S.xm(k) = S.xm(k-1) + S.vm(k) * cos(S.theta_m(k-1)) * P.T;
    S.ym(k) = S.ym(k-1) + S.vm(k) * sin(S.theta_m(k-1)) * P.T;
    S.theta_m(k) = wrapPi(S.theta_m(k-1) + S.wm(k) * P.T);

    % ----- MAE -----
    S.MAEALL(k) = mean(abs(S.EX(2:k)) + abs(S.EY(2:k)));

    % ================= Critic =================
    phi = criticFeatures(ex, ey, etheta, ev, ew, cev, cew);
    S.Vhat(k) = Wc' * phi;

    S.cost(k) = P.Qx*ex^2 + P.Qy*ey^2 + P.Qth*etheta^2 ...
              + P.Qv*ev^2 + P.Qw*ew^2 ...
              + P.Ruv*S.u0_v(k+1)^2 + P.Ruw*S.u0_w(k+1)^2;

    if k == 2
        phi_prev = phi;
    else
        Vprev = Wc' * phi_prev;
        S.delta(k) = S.cost(k-1) + P.gamma * S.Vhat(k) - Vprev;
        Wc = Wc - P.alpha_c * (S.delta(k) * phi_prev + P.lambda_c * Wc);
        phi_prev = phi;
    end

    Wc_hist(:,k) = Wc;

    % ================= Actor update =================
    if k > 2
        td_sig = S.delta(k);
    else
        td_sig = S.cost(k);
    end

    Fv = adaptIT2TSK(Fv, k, e_v, ce_v, evalV, P.LLv, P.LCv, P.LSv, td_sig, 1);
    Fw = adaptIT2TSK(Fw, k, e_w, ce_w, evalW, P.LLw, P.LCw, P.LSw, td_sig, 1);

    % ----- previous error -----
    S.e_v_prev = ev;
    S.e_w_prev = ew;
end

%% ============================ 4) METRICS ===============================
S.RMSE = sqrt(sum(S.EX2 + S.EY2) / P.N);
S.MAE  = S.MAEALL(end);

fprintf('--- Error Metrics ---\n');
fprintf('RMSE = %.4f m\n', S.RMSE);
fprintf('MAE = %.4f m\n', S.MAE);

%% ============================ 5) SAVE + PLOTS ==========================
if ~exist(P.outputFolder, 'dir')
    mkdir(P.outputFolder);
end

plotPaperFigures(P, S, Wc_hist);

%% ============================ LOCAL FUNCTIONS ==========================
function P = getParams()
    P.N = 300;
    P.T = 0.1;
    P.time = (0:P.N-1)*P.T;
    P.Vr = 0.25;
    P.Wr = 0.5;
    P.kx = 0.9;
    P.ky = 0.9;
    P.kth = 0.7;
    P.kev = 2.0;
    P.kcev = 0.1;
    P.kuv = 7.0;
    P.kew = 1.9;
    P.kcew = 0.1;
    P.kuw = 6.0;
    P.LLv = 0.08;
    P.LCv = 0.01;
    P.LSv = 0.01;
    P.LLw = 0.05;
    P.LCw = 0.01;
    P.LSw = 0.01;
    P.w0 = 6;
    P.bo = 12;
    P.bu = 0.083;
    P.k1 = 0.24089;
    P.k2 = 0.2424;
    P.k3 = -0.00093603;
    P.k4 = 0.99629;
    P.k5 = -0.0057256;
    P.k6 = 1;
    P.distStart = 80;
    P.dvAmp = 3.9;
    P.dwAmp = 3.9;
    P.nPhi = 9;
    P.alpha_c = 0.08;
    P.lambda_c = 1e-4;
    P.gamma = 0.98;
    P.Qx = 8;
    P.Qy = 8;
    P.Qth = 4;
    P.Qv = 1.5;
    P.Qw = 1.5;
    P.Ruv = 0.02;
    P.Ruw = 0.02;
    P.outputFolder = 'figures_paper';
    P.exportDPI = 300;
    P.fontName = 'Times New Roman';
    P.fontSize = 12;
    P.lineWidth = 1.8;
    P.axisWidth = 1.0;
end

function S = initStates(P)
    N = P.N;
    S.xr = zeros(1,N); S.yr = zeros(1,N); S.theta_r = zeros(1,N);
    S.xm = zeros(1,N); S.ym = zeros(1,N); S.theta_m = zeros(1,N);
    S.xm(1) = 0; S.ym(1) = 0.5; S.theta_m(1) = 0;
    S.vm = zeros(1,N); S.wm = zeros(1,N);
    S.vm_dot = zeros(1,N); S.wm_dot = zeros(1,N);
    S.vd = zeros(1,N); S.wd = zeros(1,N);
    S.u0_v = zeros(1,N+1); S.u0_w = zeros(1,N+1);
    S.ex = zeros(1,N); S.ey = zeros(1,N); S.etheta = zeros(1,N);
    S.ev = zeros(1,N); S.ew = zeros(1,N);
    S.cev = zeros(1,N); S.cew = zeros(1,N);
    S.EX = zeros(1,N); S.EY = zeros(1,N);
    S.EX2 = zeros(1,N); S.EY2 = zeros(1,N);
    S.MAEALL = zeros(1,N);
    S.x1_v = 0; S.x2_v = 0; S.x1_w = 0; S.x2_w = 0;
    S.x1v_hist = zeros(1,N); S.x2v_hist = zeros(1,N);
    S.x1w_hist = zeros(1,N); S.x2w_hist = zeros(1,N);
    S.vdd = 0; S.wdd = 0;
    S.vdd_hist = zeros(1,N); S.wdd_hist = zeros(1,N);
    S.dv = zeros(1,N); S.dw = zeros(1,N);
    S.cost = zeros(1,N); S.Vhat = zeros(1,N); S.delta = zeros(1,N);
    S.e_v_prev = 0; S.e_w_prev = 0;
end

function [xr, yr, theta_r] = refStep(xr_prev, yr_prev, theta_prev, Vr, Wr, T)
    xr = xr_prev + cos(theta_prev) * Vr * T;
    yr = yr_prev + sin(theta_prev) * Vr * T;
    theta_r = wrapPi(theta_prev + Wr * T);
end

function [ex, ey, etheta, vd, wd] = kinematicController(xm, ym, theta_m, xr, yr, theta_r, P)
    ex = (xr - xm)*cos(theta_m) + (yr - ym)*sin(theta_m);
    ey = -(xr - xm)*sin(theta_m) + (yr - ym)*cos(theta_m);
    etheta = wrapPi(theta_r - theta_m);
    vd = P.kx * ex + P.Vr * cos(etheta);
    wd = P.ky * P.Vr * ey + P.Wr + P.kth * sin(etheta);
end

function fis = initFIS(N)
    Np = N + 1;
    eCenters = [-0.5 -0.5 -0.5 0 0 0 0.5 0.5 0.5];
    ceCenters = [-0.5 0 0.5 -0.5 0 0.5 -0.5 0 0.5];
    fis.c1 = zeros(9, Np); fis.c2 = zeros(9, Np);
    fis.s1u = zeros(9, Np); fis.s1l = zeros(9, Np);
    fis.s2u = zeros(9, Np); fis.s2l = zeros(9, Np);
    for i = 1:9
        fis.c1(i,2) = eCenters(i); fis.c2(i,2) = ceCenters(i);
        fis.s1u(i,2) = 0.25; fis.s1l(i,2) = 0.15;
        fis.s2u(i,2) = 0.25; fis.s2l(i,2) = 0.15;
    end
    a1_init = [0.1 1.5 0.5 0.5 0.9 0.2 0.9 1.0 0.8];
    a2_init = [0.9 0.01 0.5 1.0 0.9 1.0 0.9 0.0 0.2];
    fis.a1 = zeros(9, Np); fis.a2 = zeros(9, Np);
    fis.a1(:,2) = a1_init(:); fis.a2(:,2) = a2_init(:);
end

function [u0, out] = evalIT2TSK(e, ce, fis, k, ku)
    eps0 = 1e-5;
    rU = zeros(9,1); rL = zeros(9,1); du = zeros(9,1);
    for i = 1:9
        rU(i) = exp(-0.5*((e-fis.c1(i,k))/max(fis.s1u(i,k),eps0))^2) * exp(-0.5*((ce-fis.c2(i,k))/max(fis.s2u(i,k),eps0))^2);
        rL(i) = exp(-0.5*((e-fis.c1(i,k))/max(fis.s1l(i,k),eps0))^2) * exp(-0.5*((ce-fis.c2(i,k))/max(fis.s2l(i,k),eps0))^2);
        du(i) = fis.a1(i,k)*e + fis.a2(i,k)*ce;
    end
    denU = sum(rU); denL = sum(rL);
    dU = 0; dL = 0;
    if denU ~= 0, dU = sum(du.*rU)/denU; end
    if denL ~= 0, dL = sum(du.*rL)/denL; end
    u0 = ku * 0.5 * (dU + dL);
    u0 = min(max(u0, -24), 24);
    out.rU = rU; out.rL = rL; out.du = du; out.denU = denU; out.denL = denL; out.dU = dU; out.dL = dL;
end

function fis = adaptIT2TSK(fis, k, e, ce, out, LL, LC, LS, H1, H2)
    eps0 = 1e-5;
    rU = out.rU; rL = out.rL; du = out.du;
    denU = out.denU + eps0; denL = out.denL + eps0;
    dU = out.dU; dL = out.dL;
    H = 0.5*(rL/denL) + 0.5*(rU/denU);
    fis.a1(:,k+1) = fis.a1(:,k) - LL*H1*H2*H*e;
    fis.a2(:,k+1) = fis.a2(:,k) - LL*H1*H2*H*ce;
    Hc = 0.5*((du-dL)/denL) + 0.5*((du-dU)/denU);
    HFc1 = rU.*((e-fis.c1(:,k))./(max(fis.s1u(:,k),eps0).^2)) + rL.*((e-fis.c1(:,k))./(max(fis.s1l(:,k),eps0).^2));
    HFc2 = rU.*((ce-fis.c2(:,k))./(max(fis.s2u(:,k),eps0).^2)) + rL.*((ce-fis.c2(:,k))./(max(fis.s2l(:,k),eps0).^2));
    fis.c1(:,k+1) = fis.c1(:,k) - LC*H1*H2.*Hc.*HFc1;
    fis.c2(:,k+1) = fis.c2(:,k) - LC*H1*H2.*Hc.*HFc2;
    Hsu = 0.5*((du-dU)/denU); Hsl = 0.5*((du-dL)/denL);
    HFs1u = rU.*(((e-fis.c1(:,k)).^2)./(max(fis.s1u(:,k),eps0).^3));
    HFs1l = rL.*(((e-fis.c1(:,k)).^2)./(max(fis.s1l(:,k),eps0).^3));
    HFs2u = rU.*(((ce-fis.c2(:,k)).^2)./(max(fis.s2u(:,k),eps0).^3));
    HFs2l = rL.*(((ce-fis.c2(:,k)).^2)./(max(fis.s2l(:,k),eps0).^3));
    fis.s1u(:,k+1) = max(fis.s1u(:,k) - LS*H1*H2.*Hsu.*HFs1u, 1e-3);
    fis.s2u(:,k+1) = max(fis.s2u(:,k) - LS*H1*H2.*Hsu.*HFs2u, 1e-3);
    fis.s1l(:,k+1) = max(fis.s1l(:,k) - LS*H1*H2.*Hsl.*HFs1l, 1e-3);
    fis.s2l(:,k+1) = max(fis.s2l(:,k) - LS*H1*H2.*Hsl.*HFs2l, 1e-3);
end

function phi = criticFeatures(ex, ey, etheta, ev, ew, cev, cew)
    phi = [1; ex; ey; etheta; ev; ew; cev; cew; ex*ey];
end

function ang = wrapPi(ang)
    ang = atan2(sin(ang), cos(ang));
end

function plotPaperFigures(P, S, Wc_hist)
    t = P.time;
    f = createPaperFigure(P); plot(S.xr,S.yr,'--','LineWidth',P.lineWidth); hold on; plot(S.xm,S.ym,'-','LineWidth',P.lineWidth); xlabel('x (m)'); ylabel('y (m)'); legend({'Reference','Actual'},'Location','best'); title('Trajectory tracking'); axis equal; grid on; savePaperFigure(f,P,'fig01_trajectory');
    f = createPaperFigure(P); plot(t,S.vd,'--','LineWidth',P.lineWidth); hold on; plot(t,S.vm,'-','LineWidth',P.lineWidth); xlabel('Time (s)'); ylabel('Linear velocity (m/s)'); legend({'v_d','v_m'},'Location','best'); title('Linear velocity tracking'); grid on; savePaperFigure(f,P,'fig02_linear_velocity');
    f = createPaperFigure(P); plot(t,S.wd,'--','LineWidth',P.lineWidth); hold on; plot(t,S.wm,'-','LineWidth',P.lineWidth); xlabel('Time (s)'); ylabel('Angular velocity (rad/s)'); legend({'\omega_d','\omega_m'},'Location','best'); title('Angular velocity tracking'); grid on; savePaperFigure(f,P,'fig03_angular_velocity');
    f = createPaperFigure(P); plot(t,S.ex,'LineWidth',P.lineWidth); hold on; plot(t,S.ey,'LineWidth',P.lineWidth); plot(t,S.etheta,'LineWidth',P.lineWidth); xlabel('Time (s)'); ylabel('Tracking error'); legend({'e_x','e_y','e_\theta'},'Location','best'); title('Tracking errors in body frame'); grid on; savePaperFigure(f,P,'fig04_tracking_errors');
    f = createPaperFigure(P); plot(t,S.ev,'LineWidth',P.lineWidth); hold on; plot(t,S.ew,'LineWidth',P.lineWidth); xlabel('Time (s)'); ylabel('Velocity error'); legend({'e_v','e_\omega'},'Location','best'); title('Velocity errors'); grid on; savePaperFigure(f,P,'fig05_velocity_errors');
    f = createPaperFigure(P); plot((0:P.N)*P.T,S.u0_v,'LineWidth',P.lineWidth); hold on; plot((0:P.N)*P.T,S.u0_w,'LineWidth',P.lineWidth); xlabel('Time (s)'); ylabel('Actor output'); legend({'u_{0v}','u_{0\omega}'},'Location','best'); title('Actor outputs'); grid on; savePaperFigure(f,P,'fig06_actor_outputs');
    f = createPaperFigure(P); plot(t,S.vdd_hist,'LineWidth',P.lineWidth); hold on; plot(t,S.wdd_hist,'LineWidth',P.lineWidth); xlabel('Time (s)'); ylabel('Equivalent control'); legend({'v_{dd}','\omega_{dd}'},'Location','best'); title('ADRC equivalent control'); grid on; savePaperFigure(f,P,'fig07_adrc_control');
    f = createPaperFigure(P); plot(t,S.x2v_hist,'LineWidth',P.lineWidth); hold on; plot(t,S.x2w_hist,'LineWidth',P.lineWidth); xlabel('Time (s)'); ylabel('Estimated disturbance'); legend({'x_{2v}','x_{2\omega}'},'Location','best'); title('ESO disturbance estimates'); grid on; savePaperFigure(f,P,'fig08_eso_estimates');
    f = createPaperFigure(P); plot(t,S.dv,'LineWidth',P.lineWidth); hold on; plot(t,S.dw,'LineWidth',P.lineWidth); xlabel('Time (s)'); ylabel('Disturbance'); legend({'d_v','d_\omega'},'Location','best'); title('Injected disturbances'); grid on; savePaperFigure(f,P,'fig09_disturbances');
    f = createPaperFigure(P); plot(t,S.cost,'LineWidth',P.lineWidth); hold on; plot(t,S.Vhat,'LineWidth',P.lineWidth); xlabel('Time (s)'); ylabel('Signal value'); legend({'r_k','\hat V_k'},'Location','best'); title('Instantaneous cost and critic value'); grid on; savePaperFigure(f,P,'fig10_cost_value');
    f = createPaperFigure(P); plot(t,S.delta,'LineWidth',P.lineWidth); xlabel('Time (s)'); ylabel('TD error'); title('Temporal-difference error'); grid on; savePaperFigure(f,P,'fig11_td_error');
    f = createPaperFigure(P); plot(t,Wc_hist','LineWidth',1.0); xlabel('Time (s)'); ylabel('Weight value'); title('Critic weight evolution'); grid on; savePaperFigure(f,P,'fig12_critic_weights');
    f = createPaperFigure(P); tiledlayout(3,1,'TileSpacing','compact','Padding','compact'); nexttile; plot(t,S.xr,'--','LineWidth',P.lineWidth); hold on; plot(t,S.xm,'-','LineWidth',P.lineWidth); ylabel('x (m)'); legend({'x_r','x_m'},'Location','best'); grid on; nexttile; plot(t,S.yr,'--','LineWidth',P.lineWidth); hold on; plot(t,S.ym,'-','LineWidth',P.lineWidth); ylabel('y (m)'); legend({'y_r','y_m'},'Location','best'); grid on; nexttile; plot(t,S.theta_r,'--','LineWidth',P.lineWidth); hold on; plot(t,S.theta_m,'-','LineWidth',P.lineWidth); ylabel('\theta (rad)'); xlabel('Time (s)'); legend({'\theta_r','\theta_m'},'Location','best'); grid on; savePaperFigure(f,P,'fig13_state_tracking');
    idx = 2:P.N; f = createPaperFigure(P); plot(t(idx),S.MAEALL(idx),'LineWidth',P.lineWidth); xlabel('Time (s)'); ylabel('MAE (m)'); title('Mean absolute error'); grid on; savePaperFigure(f,P,'fig14_mae');
end

function f = createPaperFigure(P)
    f = figure('Color','w','Position',[100 100 760 520]);
    ax = gca; ax.FontName = P.fontName; ax.FontSize = P.fontSize; ax.LineWidth = P.axisWidth; ax.Box = 'on'; ax.GridAlpha = 0.18; ax.MinorGridAlpha = 0.10; grid minor;
end

function savePaperFigure(figHandle, P, baseName)
    set(findall(figHandle,'Type','text'),'FontName',P.fontName,'FontSize',P.fontSize);
    set(findall(figHandle,'Type','axes'),'FontName',P.fontName,'FontSize',P.fontSize,'LineWidth',P.axisWidth);
    exportgraphics(figHandle, fullfile(P.outputFolder, [baseName '.png']), 'Resolution', P.exportDPI);
    savefig(figHandle, fullfile(P.outputFolder, [baseName '.fig']));
end
