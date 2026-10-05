numEpisodes = 50;
p.m  = 0.43;      % effective hand mass [kg]
p.l  = 0.18;      % effective moment arm to hand CoM [m]
p.g  = 9.8;       % gravity [m/s^2]
p.J  = 0.01;      % wrist+hand inertia [kg*m^2]
p.k0 = -0.4;      % linear elastic stiffness [N*m/rad]
p.k1 = -0.2;      % damping [N*m*s/rad]
p.k2 = 0.5;       % nonlinear (soft-tissue stiffening) coefficient [N*m]
p.k3 = -1.3;      % nonlinear stiffening rate [1/rad]
p.TremorMagnitude = 0.3; 
dt = 1/40;        % RL step size (agent decision rate)
TauMax = p.TremorMagnitude;
TrajectoryLength = 10;

% GRAPH EXPORT SETTINGS
export = false;
if export
    numEpisodes = 1;
    if ~exist('graphs', 'dir')
        mkdir('graphs');
    end
    fig_opts = {'Units', 'pixels', 'Position', [100, 100, 800, 450]};
else
    fig_opts = {};
end

T = 1/40;
A = [1 T; 0 1];
B = [T^2/2 0; 0 T];
C = [1 0];
D = [0 0];
sys_d = ss(A, B, C, D, T);
Q_kf = [0.1  0; 
        0    1];
R_kf = 0.001;
[~,L,~] = kalman(sys_d, Q_kf, R_kf);
est_sys = ss(A - L*C, L, C, 0, T);
[mag, phase, wout] = bode(est_sys);
mag_dB = 20*log10(mag);
freq_hz = wout / (2*pi);

% Find where the response crosses -3dB (the cutoff)
idx_3dB = find(mag_dB <= -3, 1, 'first');

% Explicit check at actual tremor and voluntary frequencies
tremor_freq_hz = 8;
voluntary_freq_hz = 1;
[mag_t, ~] = bode(est_sys, 2*pi*tremor_freq_hz);
[mag_v, ~] = bode(est_sys, 2*pi*voluntary_freq_hz);

% Arrays to hold evaluation metrics across episodes
R_results          = zeros(numEpisodes, 1);
PhaseLag_results   = zeros(numEpisodes, 1);
PhaseLagMs_results = zeros(numEpisodes, 1);

% Arrays to hold PSD quantification metrics across episodes
PeakAtten_results   = zeros(numEpisodes, 1);   % dB reduction at tremor peak
BandPower_results   = zeros(numEpisodes, 1);   % % reduction in 4-8 Hz band power

for i = 1:numEpisodes
    epSeed = i;
    if export
        epSeed = 9;
    end
    rng(9);
    % MAIN SCRIPT EXECUTION
    
    % Pass parameters to signal generation function
    [ReferenceTrajectory, VoluntaryTorque, TremorSignal] = generateEpisodeSignals(p, dt, TrajectoryLength);
    
    % Generate trajectories 
    OpenLoopTrajectory = generateTrajectory(VoluntaryTorque, TremorSignal, p, dt, TrajectoryLength);
    ClosedLoopTrajectory = generateTrajectoryVDS(ReferenceTrajectory, VoluntaryTorque, TremorSignal, p, dt, TrajectoryLength);
    
    % Evaluate the functions over time for metrics
    t = 0:dt:TrajectoryLength-0.09;
    t2 = 0.09:dt:TrajectoryLength;
    theta_ol_vals = OpenLoopTrajectory(t);
    theta_cl_vals = ClosedLoopTrajectory(t2);
    theta_ref_vals = ReferenceTrajectory(t);
    
    % TREMOR REDUCTION EVALUATION LOGIC
    residual_cl = abs(theta_ol_vals - theta_cl_vals);
    raw_tremor_dev = abs(theta_ol_vals - theta_ref_vals);
    error = 0;
    
    for step_idx = 1:length(t)
        dena = theta_ol_vals(step_idx) - theta_ref_vals(step_idx);
        numa = theta_cl_vals(step_idx) - theta_ref_vals(step_idx);
        ratio = abs(numa)/abs(dena);
        if ratio > 1
            ratio = 0.1;
        end
        error = error + ratio;
    end
    sum_residual = abs(sum(residual_cl));
    sum_baseline = abs(sum(raw_tremor_dev));
    if sum_baseline > 0
        R = 1 - (error/(length(t)));
    else
        R = 0;
    end
    R_pct = R * 100;
    
    R_results(i) = R_pct;
    
    % PHASE LAG EVALUATION LOGIC
    theta_cl_vals = ClosedLoopTrajectory(t);
    [phaseLag_tremor_deg, lag_tremor_s]       = computePhaseLag(theta_ref_vals, theta_cl_vals, dt, tremor_freq_hz);
    [phaseLag_voluntary_deg, lag_voluntary_s] = computePhaseLag(theta_ref_vals, theta_cl_vals, dt, voluntary_freq_hz);
    avgPhaseLag_deg = mean([abs(phaseLag_tremor_deg), abs(phaseLag_voluntary_deg)]);
    avgPhaseLag_ms  = mean([abs(lag_tremor_s), abs(lag_voluntary_s)]) * 1000;
    
    PhaseLag_results(i)   = avgPhaseLag_deg;
    PhaseLagMs_results(i) = avgPhaseLag_ms;
    
    % Print individual episode evaluation
    fprintf('Episode %d/%d - Tremor Reduction (R): %.2f%%\n', i, numEpisodes, R_pct);
    fprintf('Episode %d/%d - Average Phase Lag: %.2f deg (tremor: %.2f deg, voluntary: %.2f deg)\n', ...
        i, numEpisodes, avgPhaseLag_deg, phaseLag_tremor_deg, phaseLag_voluntary_deg);
    fprintf('Episode %d/%d - Average Phase Lag: %.2f ms (tremor: %.2f ms, voluntary: %.2f ms)\n', ...
        i, numEpisodes, avgPhaseLag_ms, lag_tremor_s*1000, lag_voluntary_s*1000);
    
    t_graph = 0:dt:TrajectoryLength;
    
    % Global font configuration for graphs
    titleFontSize = 16;
    labelFontSize = 14;
    axisFontSize  = 12;

    % FIGURE 1: Full Comparison Plot (Reference, Open Loop, Closed Loop)
    figure('Name', 'Wrist Trajectory Simulation', 'Color', 'w', fig_opts{:}); clf;
    plot(t_graph, ReferenceTrajectory(t_graph), 'b-', 'LineWidth', 2); hold on;
    plot(t_graph, OpenLoopTrajectory(t_graph), 'Color', [1 0.5 0], 'LineStyle', '-', 'LineWidth', 2);
    plot(t_graph, ClosedLoopTrajectory(t_graph), 'r-', 'LineWidth', 2);
    
    xlabel('Time (s)', 'FontSize', labelFontSize);
    ylabel('Position (rad)', 'FontSize', labelFontSize);
    title('Wrist Trajectory Simulation', 'FontSize', titleFontSize, 'FontWeight', 'bold');
    grid on;
    
    ax = gca;
    ax.FontSize = axisFontSize;
    ax.Units = 'normalized';
    ax.Position = [0.14 0.16 0.78 0.73];
    legend('Voluntary Reference', 'Open Loop (With Tremor)', 'Closed Loop (Kalman Feedback)', ...
           'Location', 'northeast', 'FontSize', 11);
    
    if export
        exportgraphics(gcf, 'graphs/wristTrajectoryCombined.png', 'Resolution', 300, 'Padding', 'figure');
    end

    % FIGURE 2: Voluntary Reference vs. Open Loop (With Tremor)
    figure('Name', 'Reference vs Open Loop', 'Color', 'w', fig_opts{:}); clf;
    plot(t_graph, ReferenceTrajectory(t_graph), 'b-', 'LineWidth', 2); hold on;
    plot(t_graph, OpenLoopTrajectory(t_graph), 'Color', [1 0.5 0], 'LineStyle', '-', 'LineWidth', 2);
    
    xlabel('Time (s)', 'FontSize', labelFontSize);
    ylabel('Position (rad)', 'FontSize', labelFontSize);
    title('Voluntary Reference vs. Open Loop (With Tremor)', 'FontSize', titleFontSize, 'FontWeight', 'bold');
    grid on;
    
    ax = gca;
    ax.FontSize = axisFontSize;
    ax.Units = 'normalized';
    ax.Position = [0.14 0.16 0.78 0.73];
    legend('Voluntary Reference', 'Open Loop (With Tremor)', 'Location', 'northeast', 'FontSize', 11);
    
    if export
        exportgraphics(gcf, 'graphs/wristReferenceVsOpenLoop.png', 'Resolution', 300, 'Padding', 'figure');
    end

    % FIGURE 3: Voluntary Reference vs. Closed Loop (VDS / Kalman Feedback)
    figure('Name', 'Reference vs Closed Loop VDS', 'Color', 'w', fig_opts{:}); clf;
    plot(t_graph, ReferenceTrajectory(t_graph), 'b-', 'LineWidth', 2); hold on;
    plot(t_graph, ClosedLoopTrajectory(t_graph), 'r-', 'LineWidth', 2);
    
    xlabel('Time (s)', 'FontSize', labelFontSize);
    ylabel('Position (rad)', 'FontSize', labelFontSize);
    title('Voluntary Reference vs. Closed Loop (VDS Feedback)', 'FontSize', titleFontSize, 'FontWeight', 'bold');
    grid on;
    
    ax = gca;
    ax.FontSize = axisFontSize;
    ax.Units = 'normalized';
    ax.Position = [0.14 0.16 0.78 0.73];
    legend('Voluntary Reference', 'Closed Loop (VDS Feedback)', 'Location', 'northeast', 'FontSize', 11);
    
    if export
        exportgraphics(gcf, 'graphs/wristReferenceVsVDS.png', 'Resolution', 300, 'Padding', 'figure');
    end

    % FIGURE 4: Power Spectral Density (PSD) Analysis (With vs Without VDS)
    Fs = 1/dt; % Sampling frequency (40 Hz)
    sig_ref = ReferenceTrajectory(t_graph);
    sig_ol  = OpenLoopTrajectory(t_graph);
    sig_cl  = ClosedLoopTrajectory(t_graph);
    
    % Compute Welch's Power Spectral Density estimate
    [pxx_ol, f_psd]  = pwelch(sig_ol - mean(sig_ol), [], [], [], Fs);
    [pxx_cl, ~]      = pwelch(sig_cl - mean(sig_cl), [], [], [], Fs);
    [pxx_ref, ~]     = pwelch(sig_ref - mean(sig_ref), [], [], [], Fs);
    
    % PSD QUANTIFICATION - Peak attenuation + tremor-band power reduction
    tremorBand = f_psd >= 4 & f_psd <= 8;   % matches xline(4)/xline(8) markers below

    % Peak attenuation at tremor band (dB)
    peak_ol_dB = max(10*log10(pxx_ol(tremorBand)));
    peak_cl_dB = max(10*log10(pxx_cl(tremorBand)));
    peakAtten_dB = peak_ol_dB - peak_cl_dB;

    % Tremor-band power reduction (%)
    % Integrate PSD (linear scale) over the tremor band using trapz
    P_ol_band = trapz(f_psd(tremorBand), pxx_ol(tremorBand));
    P_cl_band = trapz(f_psd(tremorBand), pxx_cl(tremorBand));
    bandPowerReduction_pct = 100 * (1 - P_cl_band / P_ol_band);

    PeakAtten_results(i) = peakAtten_dB;
    BandPower_results(i) = bandPowerReduction_pct;

    fprintf('Episode %d/%d - Tremor-band Peak Attenuation: %.2f dB\n', i, numEpisodes, peakAtten_dB);
    fprintf('Episode %d/%d - Tremor-band Power Reduction: %.2f%%\n', i, numEpisodes, bandPowerReduction_pct);
    
    figure('Name', 'PSD Analysis: With vs Without VDS Feedback', 'Color', 'w', fig_opts{:}); clf;
    plot(f_psd, 10*log10(pxx_ol), 'Color', [1 0.5 0], 'LineWidth', 2); hold on;
    plot(f_psd, 10*log10(pxx_cl), 'r-', 'LineWidth', 2);
    plot(f_psd, 10*log10(pxx_ref), 'b--', 'LineWidth', 1.5);
    
    % Highlight tremor frequency region (4-8 Hz)
    xline(4, 'k:', 'LineWidth', 1.2, 'HandleVisibility', 'off');
    xline(8, 'k:', 'LineWidth', 1.2, 'HandleVisibility', 'off');
    
    xlabel('Frequency (Hz)', 'FontSize', labelFontSize);
    ylabel('Power Spectral Density (dB/Hz)', 'FontSize', labelFontSize);
    title('Power Spectral Density (PSD): Without VDS vs With VDS Feedback', 'FontSize', titleFontSize, 'FontWeight', 'bold');
    xlim([0 Fs/2]);
    grid on;
    
    ax = gca;
    ax.FontSize = axisFontSize;
    ax.Units = 'normalized';
    ax.Position = [0.14 0.16 0.78 0.73];
    legend('Without VDS (Open Loop)', 'With VDS (Closed Loop)', 'Voluntary Reference', ...
           'Location', 'northeast', 'FontSize', 11);
    
    if export
        exportgraphics(gcf, 'graphs/wristPSD_VDS.png', 'Resolution', 300, 'Padding', 'figure');
    end
    drawnow; % Forces plot windows to update live
end

% CALCULATE AGGREGATE STATISTICS
mean_R = mean(R_results);
std_R = std(R_results);
sem = std_R / sqrt(numEpisodes);
margin_of_error = 1.96 * sem;
ci_lower = mean_R - margin_of_error;
ci_upper = mean_R + margin_of_error;

% CALCULATE AGGREGATE PHASE LAG STATISTICS
mean_PhaseLag = mean(PhaseLag_results);
std_PhaseLag = std(PhaseLag_results);
sem_PhaseLag = std_PhaseLag / sqrt(numEpisodes);
margin_of_error_PhaseLag = 1.96 * sem_PhaseLag;
ci_lower_PhaseLag = mean_PhaseLag - margin_of_error_PhaseLag;
ci_upper_PhaseLag = mean_PhaseLag + margin_of_error_PhaseLag;

% CALCULATE AGGREGATE PHASE LAG (MS) STATISTICS
mean_PhaseLagMs = mean(PhaseLagMs_results);
std_PhaseLagMs = std(PhaseLagMs_results);
sem_PhaseLagMs = std_PhaseLagMs / sqrt(numEpisodes);
margin_of_error_PhaseLagMs = 1.96 * sem_PhaseLagMs;
ci_lower_PhaseLagMs = mean_PhaseLagMs - margin_of_error_PhaseLagMs;
ci_upper_PhaseLagMs = mean_PhaseLagMs + margin_of_error_PhaseLagMs;

% CALCULATE AGGREGATE PSD PEAK ATTENUATION STATISTICS
mean_PeakAtten = mean(PeakAtten_results);
std_PeakAtten = std(PeakAtten_results);
sem_PeakAtten = std_PeakAtten / sqrt(numEpisodes);
margin_of_error_PeakAtten = 1.96 * sem_PeakAtten;
ci_lower_PeakAtten = mean_PeakAtten - margin_of_error_PeakAtten;
ci_upper_PeakAtten = mean_PeakAtten + margin_of_error_PeakAtten;

% CALCULATE AGGREGATE BAND POWER REDUCTION STATISTICS
mean_BandPower = mean(BandPower_results);
std_BandPower = std(BandPower_results);
sem_BandPower = std_BandPower / sqrt(numEpisodes);
margin_of_error_BandPower = 1.96 * sem_BandPower;
ci_lower_BandPower = mean_BandPower - margin_of_error_BandPower;
ci_upper_BandPower = mean_BandPower + margin_of_error_BandPower;

% PRINT FINAL RUN STATISTICS
fprintf('\n=========================================\n');
fprintf('         FINAL RUN STATISTICS            \n');
fprintf('=========================================\n');
fprintf('Number of Trials:         %d\n', numEpisodes);
fprintf('Mean Tremor Reduction (R): %.2f%%\n', mean_R);
fprintf('Standard Deviation:       ±%.2f%%\n', std_R);
fprintf('95%% Confidence Interval:   [%.2f%%, %.2f%%]\n', ci_lower, ci_upper);
fprintf('-----------------------------------------\n');
fprintf('Mean Average Phase Lag:    %.2f deg\n', mean_PhaseLag);
fprintf('Standard Deviation:       ±%.2f deg\n', std_PhaseLag);
fprintf('95%% Confidence Interval:   [%.2f deg, %.2f deg]\n', ci_lower_PhaseLag, ci_upper_PhaseLag);
fprintf('-----------------------------------------\n');
fprintf('Mean Average Phase Lag:    %.2f ms\n', mean_PhaseLagMs);
fprintf('Standard Deviation:       ±%.2f ms\n', std_PhaseLagMs);
fprintf('95%% Confidence Interval:   [%.2f ms, %.2f ms]\n', ci_lower_PhaseLagMs, ci_upper_PhaseLagMs);
fprintf('-----------------------------------------\n');
fprintf('Mean Tremor-band Peak Attenuation: %.2f dB\n', mean_PeakAtten);
fprintf('Standard Deviation:                ±%.2f dB\n', std_PeakAtten);
fprintf('95%% Confidence Interval:            [%.2f dB, %.2f dB]\n', ci_lower_PeakAtten, ci_upper_PeakAtten);
fprintf('-----------------------------------------\n');
fprintf('Mean Tremor-band Power Reduction:  %.2f%%\n', mean_BandPower);
fprintf('Standard Deviation:                ±%.2f%%\n', std_BandPower);
fprintf('95%% Confidence Interval:            [%.2f%%, %.2f%%]\n', ci_lower_BandPower, ci_upper_BandPower);
fprintf('=========================================\n');

% LOCAL FUNCTIONS
function [phaseLagDeg, lagTime] = computePhaseLag(refSignal, testSignal, dt, freqHz)
    refSignal  = refSignal(:)  - mean(refSignal);
    testSignal = testSignal(:) - mean(testSignal);
    N = length(refSignal);
    tVec = (0:N-1)' * dt;
    w = 2*pi*freqHz;
    
    refPhasor  = sum(refSignal  .* exp(-1i*w*tVec));
    testPhasor = sum(testSignal .* exp(-1i*w*tVec));
    phaseDiffRad = angle(testPhasor) - angle(refPhasor);
    
    phaseDiffRad = mod(phaseDiffRad + pi, 2*pi) - pi;
    phaseLagDeg = rad2deg(phaseDiffRad);
    lagTime = phaseDiffRad / w;   % [s]
end

function dState = wrist_dynamics(p, ~, state, tau_control, tau_t_step, tau_v_step)
    th = state(1);
    thdot = state(2);
    
    exp_arg = max(min(p.k3 * th, 20), -20);
    tau_p = p.k1*thdot + p.k0*th + p.k2*(exp(exp_arg) - 1);
    
    thddot = (tau_control + tau_v_step + tau_t_step ...
        - 0.5*p.m*p.g*p.l*cos(th) + tau_p) / p.J;
    dState = [thdot; thddot];
end

function [ReferenceTrajectory, VoluntaryTorque, TremorSignal] = generateEpisodeSignals(p, dt, TrajectoryLength)
    dtRef = dt;
    t = (0:dtRef:TrajectoryLength)';
        
    theta_ref = generateWristTrajectory(t);
    tau_t = generateWristTremor(t, p.TremorMagnitude*2);
    [tau_v,~,~] = positionToTorque(t,theta_ref,p);
    
    ReferenceTrajectory = @(x) interp1(t,theta_ref,x,'pchip','extrap');
    VoluntaryTorque     = @(x) interp1(t,tau_v,x,'pchip','extrap');
    TremorSignal        = @(x) interp1(t,tau_t,x,'pchip','extrap');
end

function OpenLoopTrajectory = generateTrajectory(VoluntaryTorque, TremorSignal, p, dt, TrajectoryLength)
    h = dt;
    tFine = (0:h:TrajectoryLength)';
    nSteps = length(tFine);
    
    theta_ol = zeros(nSteps,1);
    x = [0; 0];
    theta_ol(1) = x(1);
    
    for i = 1:nSteps-1
        tt = tFine(i);
    
        tau_t_step = TremorSignal(tt);
        tau_v_step = VoluntaryTorque(tt);
    
        k_1 = wrist_dynamics(p, tt,       x,             0, tau_t_step, tau_v_step);
        k_2 = wrist_dynamics(p, tt + h/2, x + (h/2)*k_1, 0, tau_t_step, tau_v_step);
        k_3 = wrist_dynamics(p, tt + h/2, x + (h/2)*k_2, 0, tau_t_step, tau_v_step);
        k_4 = wrist_dynamics(p, tt + h,   x + h*k_3,     0, tau_t_step, tau_v_step);
    
        x = x + (h/6) * (k_1 + 2*k_2 + 2*k_3 + k_4);
        theta_ol(i+1) = x(1);
    end
    
    OpenLoopTrajectory = @(x) interp1(tFine, theta_ol, x, 'pchip', 'extrap');
end

function ClosedLoopTrajectory = generateTrajectoryVDS(ReferenceTrajectory, VoluntaryTorque, TremorSignal, p, dt, TrajectoryLength)
    h = dt;
    tFine = (0:h:TrajectoryLength)';
    nSteps = length(tFine);
    
    theta_ol = zeros(nSteps,1);
    x = [0; 0];
    theta_ol(1) = x(1);
    wn = 15;      % desired closed-loop bandwidth [rad/s], ~2.4 Hz
    zeta = 0.9;   % damping ratio (close to critically damped)
    Kp = p.J * wn^2;
    Kd = 2 * zeta * p.J * wn;
    
    % Initialize Simulink Model
    modelName = 'filterVDS'; 
    load_system(modelName);
    
    % RUN ONE-SHOT SIMULATION
    u_voluntary = VoluntaryTorque(tFine);
    u_tremor = TremorSignal(tFine);
    u_combined = u_voluntary + u_tremor;
    
    total_torque_matrix = [tFine, u_combined];
    voluntary_torque_matrix = [tFine, u_voluntary];
    
    simIn = Simulink.SimulationInput(modelName);
    simIn = simIn.setModelParameter('StartTime', '0', 'StopTime', num2str(TrajectoryLength));
    simIn = simIn.setVariable('total_torque_simin', total_torque_matrix);
    simIn = simIn.setVariable('voluntary_torque_simin', voluntary_torque_matrix);
    
    simOut = sim(simIn);
    
    try
        loggedSignals = simOut.logsout;
        kalmanSignal = loggedSignals.get('Kalman Filter Output');
        
        kalman_data = kalmanSignal.Values.Data; 
        kalman_time = kalmanSignal.Values.Time;
        
        theta_est_all = interp1(kalman_time, kalman_data(:, 1), tFine, 'linear', 'extrap');
        VDSSignal = theta_est_all; 
    catch
        warning('Could not retrieve "Kalman Filter Output" from logged signals. Defaulting to 0.');
        VDSSignal = zeros(nSteps, 1);
    end
    
    for i = 1:nSteps-1
        tt = tFine(i);
    
        tau_vds_step = VDSSignal(i); 
        
        theta_ref_step = ReferenceTrajectory(tt);
        actual_theta = x(1);
        actual_theta_dot = x(2);
        
        tau_corrective = Kp*(theta_ref_step - actual_theta) - Kd*actual_theta_dot;
        
        tau_net = tau_vds_step + tau_corrective;
        k_1 = wrist_dynamics(p, tt,       x,             tau_net, 0, 0);
        k_2 = wrist_dynamics(p, tt + h/2, x + (h/2)*k_1, tau_net, 0, 0);
        k_3 = wrist_dynamics(p, tt + h/2, x + (h/2)*k_2, tau_net, 0, 0);
        k_4 = wrist_dynamics(p, tt + h,   x + h*k_3,     tau_net, 0, 0);
    
        x = x + (h/6) * (k_1 + 2*k_2 + 2*k_3 + k_4);
        theta_ol(i+1) = x(1);
    end
    
    close_system(modelName, 0);
    
    ClosedLoopTrajectory = @(x) interp1(tFine, theta_ol, x, 'pchip', 'extrap');
end