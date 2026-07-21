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
% Explicit check at your actual tremor and voluntary frequencies
tremor_freq_hz = 8;
voluntary_freq_hz = 1;
[mag_t, ~] = bode(est_sys, 2*pi*tremor_freq_hz);
[mag_v, ~] = bode(est_sys, 2*pi*voluntary_freq_hz);
export = false;
if export
    % If exporting graphs, apply explicit custom sizing window
    fig_opts = {'Units', 'pixels', 'Position', [100, 100, 800, 450]};
    numEpisodes = 1;   % only run/export a single episode's graphs
else
    % Default layout behavior (keeps figures inline or docked)
    fig_opts = {};
end
% --- Array to hold Tremor Reduction (R) values for all episodes ---
R_results = zeros(numEpisodes, 1);
baseline_rms = zeros(numEpisodes, 1); %NEW
% --- Array to hold average Phase Lag (deg) values for all episodes ---
PhaseLag_results = zeros(numEpisodes, 1);
% --- Array to hold average Phase Lag (ms) values for all episodes ---
PhaseLagMs_results = zeros(numEpisodes, 1);

% --- PID GAINS ---
% Pre-tuned gains (fminsearch, RMS cost, episode seed 1)
Kp_tuned = 30.8221;
Ki_tuned = 2044.3673;
Kd_tuned = 0.7382;

for i = 1:numEpisodes
    rng(i)
    % --- MAIN SCRIPT EXECUTION ---
    
    % Pass parameters to your generation function
    [ReferenceTrajectory, VoluntaryTorque, TremorSignal] = generateEpisodeSignals(p, dt, TrajectoryLength);
    
    % Generate trajectories 
    OpenLoopTrajectory = generateTrajectory(VoluntaryTorque, TremorSignal, p, dt, TrajectoryLength);
    ClosedLoopTrajectory = generateTrajectoryVDS(ReferenceTrajectory, VoluntaryTorque, TremorSignal, p, dt, TrajectoryLength, Kp_tuned, Ki_tuned, Kd_tuned);
    
    % Evaluate the functions over time to plot them
    t = 0:dt:TrajectoryLength-0.09;
    %t2 = 0.09:dt:TrajectoryLength;
    theta_ol_vals = OpenLoopTrajectory(t);
    % theta_cl_vals = ClosedLoopTrajectory(t2);
    theta_cl_vals = ClosedLoopTrajectory(t);
    theta_ref_vals = ReferenceTrajectory(t);
    
    % --- TREMOR REDUCTION EVALUATION LOGIC ---
    % Residual tracking error of the active control system: |o - v|
    residual_cl = abs(theta_ol_vals - theta_cl_vals); % wrong, measured closed loop versus the open loop
    residual_cl = abs(theta_cl_vals - theta_ref_vals);   % correct, measures closed loops error against reference
    % Raw baseline tremor deviation on the voluntary trajectory: |t|
    raw_tremor_dev = abs(theta_ol_vals - theta_ref_vals);
    baseline_rms(i) = rms(raw_tremor_dev);   % <-- NEW
    
    % Sum-based reduction calculation matching your BC pipeline
    if rms(raw_tremor_dev) > 0
        R = 1 - rms(residual_cl) / rms(raw_tremor_dev);
    else
        R = 0;
    end
    error = 0;
    count  = 0;
    for step_idx = 1:length(t)
        dena = theta_ol_vals(step_idx) - theta_ref_vals(step_idx);
        numa = theta_cl_vals(step_idx) - theta_ref_vals(step_idx);
        ratio = 0;
        if abs(dena) > 0
            ratio = abs(numa)/abs(dena);
        end
        
        if ratio > 1
            ratio =  0;
            count = count + 1;
        end
       
        error = error + ratio;
    end
    count;
    
    sum_residual = abs(sum(residual_cl));
    sum_baseline = abs(sum(raw_tremor_dev));
    a = sum(abs(residual_cl)/abs(raw_tremor_dev));
    if sum_baseline > 0
        R = 1 - (error/(length(t)-count));
    else
        R = 0;
    end
    R_pct = R * 100;
    
    % Save result to the array
    R_results(i) = R_pct;
    
    % --- PHASE LAG EVALUATION LOGIC ---
    % Phase lag of the closed-loop (Kalman-corrected) trajectory relative
    % to the voluntary reference, evaluated at the tremor frequency and
    % the voluntary movement frequency, then averaged.
    [phaseLag_tremor_deg, lag_tremor_s]    = computePhaseLag(theta_ref_vals, theta_cl_vals, dt, tremor_freq_hz);
    [phaseLag_voluntary_deg, lag_voluntary_s] = computePhaseLag(theta_ref_vals, theta_cl_vals, dt, voluntary_freq_hz);
    avgPhaseLag_deg = mean([abs(phaseLag_tremor_deg), abs(phaseLag_voluntary_deg)]);
    avgPhaseLag_ms = mean([abs(lag_tremor_s), abs(lag_voluntary_s)]) * 1000;
    
    % Save result to the array
    PhaseLag_results(i) = avgPhaseLag_deg;
    PhaseLagMs_results(i) = avgPhaseLag_ms;
    
    % Print individual episode evaluation to console
    fprintf('Episode %d/%d - Tremor Reduction (R): %.2f%%\n', i, numEpisodes, R_pct);
    fprintf('Episode %d/%d - Average Phase Lag: %.2f deg (tremor: %.2f deg, voluntary: %.2f deg)\n', ...
        i, numEpisodes, avgPhaseLag_deg, phaseLag_tremor_deg, phaseLag_voluntary_deg);
    fprintf('Episode %d/%d - Average Phase Lag: %.2f ms (tremor: %.2f ms, voluntary: %.2f ms)\n', ...
        i, numEpisodes, avgPhaseLag_ms, lag_tremor_s*1000, lag_voluntary_s*1000);
    
    % Plotting results
    t_graph = 0:dt:TrajectoryLength;
    ref_vals_graph = ReferenceTrajectory(t_graph);
    ol_vals_graph  = OpenLoopTrajectory(t_graph);
    cl_vals_graph  = ClosedLoopTrajectory(t_graph);
    % --- Figure 1: combined (reference + open loop + closed loop) ---
    figure(1); clf(1);
    if ~isempty(fig_opts), set(1, fig_opts{:}); end
    plot(t_graph, ref_vals_graph, 'g-', 'LineWidth', 1.5); hold on;
    plot(t_graph, ol_vals_graph, 'b-', 'LineWidth', 1.5);
    plot(t_graph, cl_vals_graph, 'r-', 'LineWidth', 1.5);
    grid on;
    box off;
    xlabel('Time (s)', 'FontSize', 14);
    ylabel('Position (rad)', 'FontSize', 14);
    title(sprintf('Episode %d: Wrist Trajectory Simulation - %.2f%% Tremor Reduction', i, R_pct), ...
        'FontSize', 15, 'FontWeight', 'normal');
    ax1 = gca;
    ax1.FontSize = 13;
    ax1.LineWidth = 1.2;
    ax1.TickDir = 'out';
    ax1.Units = 'normalized';
    ax1.Position = [0.12 0.15 0.80 0.75];
    legend('Voluntary Reference', 'Open Loop (With Tremor)', 'Closed Loop (Kalman Feedback)', 'Location', 'best');
    drawnow; % Forces the plot window to update live
    if export
        exportgraphics(gcf, 'wristTrajectoryCombined.png', 'Resolution', 300, 'Padding', 'figure');
    end
    % --- Figure 2: reference vs open loop only ---
    figure(2); clf(2);
    if ~isempty(fig_opts), set(2, fig_opts{:}); end
    plot(t_graph, ref_vals_graph, 'g-', 'LineWidth', 1.5); hold on;
    plot(t_graph, ol_vals_graph, 'b-', 'LineWidth', 1.5);
    grid on;
    box off;
    xlabel('Time (s)', 'FontSize', 14);
    ylabel('Position (rad)', 'FontSize', 14);
    title('Reference vs. Open Loop Trajectory', ...
        'FontSize', 15, 'FontWeight', 'normal');
    ax2 = gca;
    ax2.FontSize = 13;
    ax2.LineWidth = 1.2;
    ax2.TickDir = 'out';
    ax2.Units = 'normalized';
    ax2.Position = [0.12 0.15 0.80 0.75];
    legend('Voluntary Reference', 'Open Loop (With Tremor)', 'Location', 'best');
    drawnow;
    if export
        exportgraphics(gcf, 'wristReferenceVsOpenLoop.png', 'Resolution', 300, 'Padding', 'figure');
    end
    % --- Figure 3: reference vs closed loop only ---
    figure(3); clf(3);
    if ~isempty(fig_opts), set(3, fig_opts{:}); end
    plot(t_graph, ref_vals_graph, 'g-', 'LineWidth', 1.5); hold on;
    plot(t_graph, cl_vals_graph, 'r-', 'LineWidth', 1.5);
    grid on;
    box off;
    xlabel('Time (s)', 'FontSize', 14);
    ylabel('Position (rad)', 'FontSize', 14);
    title('Reference vs. VDS-Controlled Trajectory', ...
        'FontSize', 15, 'FontWeight', 'normal');
    ax3 = gca;
    ax3.FontSize = 13;
    ax3.LineWidth = 1.2;
    ax3.TickDir = 'out';
    ax3.Units = 'normalized';
    ax3.Position = [0.12 0.15 0.80 0.75];
    legend('Voluntary Reference', 'Closed Loop (Kalman Feedback)', 'Location', 'best');
    drawnow;
    if export
        exportgraphics(gcf, 'wristReferenceVsClosedLoop.png', 'Resolution', 300, 'Padding', 'figure');
    end
end
% --- CALCULATE AGGREGATE STATISTICS ---
mean_R = mean(R_results);
std_R = std(R_results);
% Calculate 95% Confidence Interval using standard normal distribution approximation (z = 1.96)
sem = std_R / sqrt(numEpisodes);
margin_of_error = 1.96 * sem;
ci_lower = mean_R - margin_of_error;
ci_upper = mean_R + margin_of_error;
% --- CALCULATE AGGREGATE PHASE LAG STATISTICS ---
mean_PhaseLag = mean(PhaseLag_results);
std_PhaseLag = std(PhaseLag_results);
sem_PhaseLag = std_PhaseLag / sqrt(numEpisodes);
margin_of_error_PhaseLag = 1.96 * sem_PhaseLag;
ci_lower_PhaseLag = mean_PhaseLag - margin_of_error_PhaseLag;
ci_upper_PhaseLag = mean_PhaseLag + margin_of_error_PhaseLag;
% --- CALCULATE AGGREGATE PHASE LAG (MS) STATISTICS ---
mean_PhaseLagMs = mean(PhaseLagMs_results);
std_PhaseLagMs = std(PhaseLagMs_results);
sem_PhaseLagMs = std_PhaseLagMs / sqrt(numEpisodes);
margin_of_error_PhaseLagMs = 1.96 * sem_PhaseLagMs;
ci_lower_PhaseLagMs = mean_PhaseLagMs - margin_of_error_PhaseLagMs;
ci_upper_PhaseLagMs = mean_PhaseLagMs + margin_of_error_PhaseLagMs;
% --- PRINT FINAL RUN STATISTICS ---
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
fprintf('=========================================\n');
%testing outputs, can delete
fprintf('\n--- Baseline (open-loop vs reference) RMS deviation ---\n');
fprintf('Mean: %.4f   Std: %.4f   Max: %.4f\n', ...
mean(baseline_rms), std(baseline_rms), max(baseline_rms));
fprintf('Ep %d - Ref range: [%.3f, %.3f]   OL range: [%.3f, %.3f]\n', ...
    i, min(theta_ref_vals), max(theta_ref_vals), min(theta_ol_vals), max(theta_ol_vals));
fprintf('OL range: [%.3f, %.3f]  any NaN: %d\n', min(theta_ol_vals), max(theta_ol_vals), any(isnan(theta_ol_vals)));

% --- LOCAL FUNCTIONS ---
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
    
    ReferenceTrajectory = @(x) ...
        interp1(t,theta_ref,x,'pchip','extrap');
    VoluntaryTorque = @(x) ...
        interp1(t,tau_v,x,'pchip','extrap');
    TremorSignal = @(x) ...
        interp1(t,tau_t,x,'pchip','extrap');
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

function ClosedLoopTrajectory = generateTrajectoryVDS(ReferenceTrajectory, VoluntaryTorque, TremorSignal, p, dt, TrajectoryLength, Kp, Ki, Kd)
    h = dt;
    tFine = (0:h:TrajectoryLength)';
    nSteps = length(tFine);
    
    theta_ol = zeros(nSteps,1);
    x = [0; 0];
    theta_ol(1) = x(1);
    wn = 15;      % desired closed-loop bandwidth [rad/s], ~2.4 Hz
    zeta = 0.9;   % damping ratio (close to critically damped)
    if nargin < 7 || isempty(Kp)
        Kp = 4* (p.J * wn^2);
    end
    if nargin < 8 || isempty(Ki)
        Ki = 1.4*Kp;
    end
    if nargin < 9 || isempty(Kd)
        Kd = 2 * zeta * p.J * wn;
    end
    I_max = 5; % anti-windup
    integral_error = 0;
    
    % --- Initialize Simulink Model ---
    modelName = 'filterVDS'; 
    load_system(modelName);
    
    % --- RUN ONE-SHOT SIMULATION ---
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
    
    % --- Retrieve the entire Kalman Filter history ---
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
        
        pos_error = theta_ref_step - actual_theta;         
        integral_error = integral_error + pos_error * h;   
        integral_error = max(min(integral_error, I_max), -I_max); 
        
        tau_corrective = Kp*pos_error - Kd*actual_theta_dot + Ki*integral_error;  
        
        tau_net = tau_vds_step + tau_corrective;
        
        k_1 = wrist_dynamics(p, tt,       x,             tau_net, 0, 0);
        k_2 = wrist_dynamics(p, tt + h/2, x + (h/2)*k_1, tau_net, 0, 0);
        k_3 = wrist_dynamics(p, tt + h/2, x + (h/2)*k_2, tau_net, 0, 0);
        k_4 = wrist_dynamics(p, tt + h,   x + h*k_3,     tau_net, 0, 0);
    
        x = x + (h/6) * (k_1 + 2*k_2 + 2*k_3 + k_4);
        theta_ol(i+1) = x(1);
    end
    
    ClosedLoopTrajectory = @(x) interp1(tFine, theta_ol, x, 'pchip', 'extrap');
end