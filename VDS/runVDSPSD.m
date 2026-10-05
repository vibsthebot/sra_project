numEpisodes = 10;
p.m  = 0.43;      % effective hand mass [kg]
p.l  = 0.18;      % effective moment arm to hand CoM [m]
p.g  = 9.8;      % gravity [m/s^2]
p.J  = 0.01;     % wrist+hand inertia [kg*m^2]
p.k0 = -0.4;     % linear elastic stiffness [N*m/rad]
p.k1 = -0.2;     % damping [N*m*s/rad]
p.k2 = 0.5;      % nonlinear (soft-tissue stiffening) coefficient [N*m]
p.k3 = -1.3;     % nonlinear stiffening rate [1/rad]
p.TremorMagnitude = 0.3; 
dt = 1/40;       % RL step size (agent decision rate)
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

% --- Array to hold Tremor Reduction (R) values for all episodes ---
R_results = zeros(numEpisodes, 1);

% --- Accumulators for PSD averaging across all episodes ---
Pxx_ol_all = [];
Pxx_cl_all = [];
f_psd = [];

for i = 1:numEpisodes
    rng(i)
    % --- MAIN SCRIPT EXECUTION ---
    
    % Pass parameters to your generation function
    [ReferenceTrajectory, VoluntaryTorque, TremorSignal] = generateEpisodeSignals(p, dt, TrajectoryLength);
    
    % Generate trajectories 
    OpenLoopTrajectory = generateTrajectory(VoluntaryTorque, TremorSignal, p, dt, TrajectoryLength);
    ClosedLoopTrajectory = generateTrajectoryVDS(ReferenceTrajectory, VoluntaryTorque, TremorSignal, p, dt, TrajectoryLength);
    
    % Evaluate the functions over time to plot them
    t = 0:dt:TrajectoryLength-0.09;
    t2 = 0.09:dt:TrajectoryLength;
    theta_ol_vals = OpenLoopTrajectory(t);        % added, was missing
    theta_cl_vals = ClosedLoopTrajectory(t2);
    theta_ref_vals = ReferenceTrajectory(t);
    
    % --- TREMOR REDUCTION EVALUATION LOGIC ---
    % Residual tracking error of the active control system: |o - v|
    residual_cl = abs(theta_ol_vals - theta_cl_vals); % wrong, measured closed loop versus the open loop
    residual_cl = abs(theta_cl_vals - theta_ref_vals);   % correct, measures closed loops error against reference

    % Raw baseline tremor deviation on the voluntary trajectory: |t|
    raw_tremor_dev = abs(theta_ol_vals - theta_ref_vals);
    % Sum-based reduction calculation matching your BC pipeline
    if rms(raw_tremor_dev) > 0
    R = 1 - rms(residual_cl) / rms(raw_tremor_dev);
else
    R = 0;
end
    R_pct = R * 100;
    
    % Save result to the array
    R_results(i) = R_pct;
    
    % Print individual episode evaluation to console
    fprintf('Episode %d/%d - Tremor Reduction (R): %.2f%%\n', i, numEpisodes, R_pct);
    
    % Plotting results
    figure(1); clf;
    t_graph = 0:dt:TrajectoryLength;
    plot(t_graph, ReferenceTrajectory(t_graph), 'g-', 'LineWidth', 1.5); hold on;
    plot(t_graph, OpenLoopTrajectory(t_graph), 'b-', 'LineWidth', 1.5);
    plot(t_graph, ClosedLoopTrajectory(t_graph), 'r--', 'LineWidth', 1.5);
    legend('Voluntary Reference', 'Open Loop (With Tremor)', 'Closed Loop (Kalman Feedback)');
    xlabel('Time (s)');
    ylabel('Position (rad)');
    title(sprintf('Episode %d: Wrist Trajectory Simulation - %.2f%% Tremor Reduction', i, R_pct));
    grid on;
    drawnow; % Forces the plot window to update live

    % --- Compute this episode's PSD and stash it for averaging later ---
    error_ol_i = theta_ol_vals - theta_ref_vals;
    error_cl_i = theta_cl_vals - theta_ref_vals;
    [Pxx_ol_i, f_i] = simplePSD(error_ol_i, 1/dt);
    [Pxx_cl_i, ~]   = simplePSD(error_cl_i, 1/dt);

    Pxx_ol_all = [Pxx_ol_all, Pxx_ol_i]; %#ok<AGROW>
    Pxx_cl_all = [Pxx_cl_all, Pxx_cl_i]; %#ok<AGROW>
    f_psd = f_i; % same frequency grid every episode (same length/Fs), just keep the last one
end

% --- CALCULATE AGGREGATE STATISTICS ---
mean_R = mean(R_results);
std_R = std(R_results);

% Calculate 95% Confidence Interval using standard normal distribution approximation (z = 1.96)
sem = std_R / sqrt(numEpisodes);
margin_of_error = 1.96 * sem;
ci_lower = mean_R - margin_of_error;
ci_upper = mean_R + margin_of_error;

% --- PRINT FINAL RUN STATISTICS ---
fprintf('\n=========================================\n');
fprintf('         FINAL RUN STATISTICS            \n');
fprintf('=========================================\n');
fprintf('Number of Trials:         %d\n', numEpisodes);
fprintf('Mean Tremor Reduction (R): %.2f%%\n', mean_R);
fprintf('Standard Deviation:       ±%.2f%%\n', std_R);
fprintf('95%% Confidence Interval:   [%.2f%%, %.2f%%]\n', ci_lower, ci_upper);
fprintf('=========================================\n');


% --- PSD-BASED FREQUENCY DOMAIN ANALYSIS (averaged over all episodes) ---
% Each episode's PSD was computed and stashed in the loop above; average
% them here so the plot/metric reflects all numEpisodes runs, not just
% whichever one happened to run last.
f = f_psd;
Pxx_ol = mean(Pxx_ol_all, 2);
Pxx_cl = mean(Pxx_cl_all, 2);

figure('Name', 'PSD of tracking error (averaged over all episodes)', 'Color', 'w');
plot(f, 10*log10(Pxx_ol), 'b-', 'LineWidth', 1.4); hold on;
plot(f, 10*log10(Pxx_cl), 'r-', 'LineWidth', 1.4);
xline(4,  'k--', 'LineWidth', 1);
xline(10, 'k--', 'LineWidth', 1);
xlim([0 15]);
xlabel('Frequency (Hz)');
ylabel('Power (dB)');
legend('Open loop error', 'Closed loop error', 'Location', 'best');
title(sprintf('PSD of Tracking Error (Averaged over %d Episodes): Open Loop vs Closed Loop', numEpisodes));
grid on;

% Quantify suppression specifically in the tremor band (4-10 Hz)
band = f >= 4 & f <= 10;
tremor_power_ol = trapz(f(band), Pxx_ol(band));
tremor_power_cl = trapz(f(band), Pxx_cl(band));
tremor_suppression_dB = 10*log10(tremor_power_ol / tremor_power_cl);

fprintf('\n=========================================\n');
fprintf('   PSD-BASED TREMOR BAND (4-10 Hz) ANALYSIS\n');
fprintf('=========================================\n');
fprintf('Open loop tremor-band power:   %.6g\n', tremor_power_ol);
fprintf('Closed loop tremor-band power: %.6g\n', tremor_power_cl);
fprintf('Tremor-band suppression:       %.2f dB\n', tremor_suppression_dB);
if tremor_suppression_dB > 0
    fprintf('--> Controller IS reducing power in the tremor band.\n');
else
    fprintf('--> Controller is ADDING power in the tremor band (worse than doing nothing here).\n');
end
fprintf('=========================================\n');

% Voluntary band (0-0.5 Hz) check, to see if voluntary tracking is affected
band_v = f >= 0 & f <= 0.5;
voluntary_power_ol = trapz(f(band_v), Pxx_ol(band_v));
voluntary_power_cl = trapz(f(band_v), Pxx_cl(band_v));
voluntary_change_dB = 10*log10(voluntary_power_ol / voluntary_power_cl);
fprintf('\nVoluntary band (0-0.5 Hz) change: %.2f dB ', voluntary_change_dB);
if voluntary_change_dB > 0
    fprintf('(closed loop tracks voluntary motion BETTER)\n');
else
    fprintf('(closed loop tracks voluntary motion WORSE)\n');
end


% --- LOCAL FUNCTIONS ---
function [Pxx, f] = simplePSD(x, Fs)
    % Simple one-sided periodogram PSD estimate using base MATLAB's fft,
    % no Signal Processing Toolbox required (drop-in style replacement
    % for pwelch, single window / no averaging across the record).
    x = x(:) - mean(x);
    N = length(x);
    Y = fft(x);
    Pxx = (abs(Y).^2) / (Fs * N);
    Pxx = Pxx(1:floor(N/2)+1);
    Pxx(2:end-1) = 2 * Pxx(2:end-1);   % fold energy from negative frequencies
    f = (0:floor(N/2))' * (Fs / N);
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

    % --- Initialize Simulink Model ---
    modelName = 'filterVDS'; 
    load_system(modelName);
    
    % --- RUN ONE-SHOT SIMULATION ---
    % 1. Evaluate the function handles over the entire time array
    u_voluntary = VoluntaryTorque(tFine);
    u_tremor = TremorSignal(tFine);
    u_combined = u_voluntary + u_tremor;
    
    % 2. Structure them as [Time, Data] matrices for Simulink's From Workspace blocks
    total_torque_matrix = [tFine, u_combined];
    voluntary_torque_matrix = [tFine, u_voluntary];
    
    % 3. Configure the simulation to run the full length once
    simIn = Simulink.SimulationInput(modelName);
    simIn = simIn.setModelParameter('StartTime', '0', 'StopTime', num2str(TrajectoryLength));
    simIn = simIn.setVariable('total_torque_simin', total_torque_matrix);
    simIn = simIn.setVariable('voluntary_torque_simin', voluntary_torque_matrix);
    
    simOut = sim(simIn);
    
    % 4. Retrieve the entire Kalman Filter history
    try
        loggedSignals = simOut.logsout;
        kalmanSignal = loggedSignals.get('Kalman Filter Output');
        
        % We extract the entire time series of state estimates.
        % Interpolate it to match tFine grid in case Simulink variable-step solver was used.
        kalman_data = kalmanSignal.Values.Data; % Dimensions: [TimeSteps x 2]
        kalman_time = kalmanSignal.Values.Time;
        
        % Extract estimated position (column 1) over the entire time grid
        theta_est_all = interp1(kalman_time, kalman_data(:, 1), tFine, 'linear', 'extrap');
        VDSSignal = theta_est_all; 
    catch
        warning('Could not retrieve "Kalman Filter Output" from logged signals. Defaulting to 0.');
        VDSSignal = zeros(nSteps, 1); % Fixed: changed from zeros(nSteps) to column vector
    end
    
    for i = 1:nSteps-1
        tt = tFine(i);
    
        % 1. Get the net torque from your VDS filter
        tau_vds_step = VDSSignal(i); 
        
        theta_ref_step = ReferenceTrajectory(tt);
        actual_theta = x(1);
        actual_theta_dot = x(2);
        
        tau_corrective = Kp*(theta_ref_step - actual_theta) - Kd*actual_theta_dot;
        
        tau_net = tau_vds_step + tau_corrective;

        % 4. Pass the stabilized net torque to the dynamics
        k_1 = wrist_dynamics(p, tt,       x,             tau_net, 0, 0);
        k_2 = wrist_dynamics(p, tt + h/2, x + (h/2)*k_1, tau_net, 0, 0);
        k_3 = wrist_dynamics(p, tt + h/2, x + (h/2)*k_2, tau_net, 0, 0);
        k_4 = wrist_dynamics(p, tt + h,   x + h*k_3,     tau_net, 0, 0);
    
        x = x + (h/6) * (k_1 + 2*k_2 + 2*k_3 + k_4);
        theta_ol(i+1) = x(1);
    end
    
    % Clean up after loop finishes
    close_system(modelName, 0);
    
    ClosedLoopTrajectory = @(x) interp1(tFine, theta_ol, x, 'pchip', 'extrap');
end
