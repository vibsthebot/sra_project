%% runImitationPolicy.m
%
% Runs the behavioral-cloning pretrained network directly against the
% REAL deepRLEnvironment, calculates the Tremor Percentage Reduction (R),
% computes phase lag, and performs Power Spectral Density (PSD) analysis.

clear; clc;

%% ---- Config ----
pretrainedFile = 'pretrainedActorBC.mat';
numEpisodes    = 50;     
pauseBetweenEpisodes = 0.0; % Set >0 if visual live plotting per step is desired
export = true; % Toggle exporting PSD graph

if export && ~exist('graphs', 'dir')
    mkdir('graphs');
end

%% ---- Physical parameters ----
p.m = 0.43; p.l = 0.18; p.g = 9.8; p.J = 0.01;
p.k0 = -0.4; p.k1 = -0.2; p.k2 = 0.5; p.k3 = -1.3;

%% ---- Load pretrained network ----
if ~isfile(pretrainedFile)
    error('%s not found. Run pretrainImitation.m first.', pretrainedFile);
end
S = load(pretrainedFile, 'net', 'obsLow', 'obsHigh', 'tauMax');
net = S.net;
obsLow = S.obsLow;
obsHigh = S.obsHigh;
tauMax_bc = S.tauMax;

%% ---- Create environment ----
env = deepRLEnvironment(p);
env.ForceZeroControl = false;   
env.PlotPauseSeconds = pauseBetweenEpisodes;
actInfo = getActionInfo(env);
if abs(tauMax_bc - actInfo.UpperLimit) > 1e-6
    warning(['tauMax mismatch: BC pretraining used %.4f, environment uses %.4f. ' ...
        'Network torque output will be scaled incorrectly.'], ...
        tauMax_bc, actInfo.UpperLimit);
end

%% ---- Arrays to hold evaluation metrics across episodes ----
episodeRewards     = zeros(1, numEpisodes);
episodeReductions  = zeros(1, numEpisodes); % Tremor Reduction (R, %)
episodePhaseLagDeg = zeros(1, numEpisodes); % Phase lag (degrees)
episodePhaseLagMs  = zeros(1, numEpisodes); % Phase lag (ms)
episodePeakAtten   = zeros(1, numEpisodes); % Peak attenuation in 4-8 Hz band (dB)
episodeBandPower   = zeros(1, numEpisodes); % Tremor band power reduction (%)

% Frequency constants for phase lag calculation
tremor_freq_hz    = 8;
voluntary_freq_hz = 1;

%% ---- Run episodes ----
for ep = 1:numEpisodes
    rng(ep);
    obs = reset(env, ep);   
    isDone = false;
    totalReward = 0;
    stepCount = 0;
    
    % --- Initialize metric accumulators ---
    sum_abs_error  = 0;   
    sum_abs_tremor = 0;  
    sum_tot_error  = 0;
    sum_a = 0;
    sum_t = 0;
    
    % --- Initialize trajectory logs for PSD and Phase Lag computation ---
    log_time          = [];
    log_theta_actual  = [];
    log_theta_ref     = [];
    log_theta_openloop= [];
    
    while ~isDone
        % Normalize observation and query network
        obsNorm = (obs - obsLow) ./ (obsHigh - obsLow);
        obsDL = dlarray(obsNorm, 'CB');
        
        % Query network action
        action = double(extractdata(forward(net, obsDL))) * tauMax_bc;
        
        [obs, reward, isDone, ~] = step(env, action);
        totalReward = totalReward + reward;
        stepCount = stepCount + 1;
        currentTime = stepCount * env.dt;
        
        % --- Extract Trajectory Values from observation vector ---
        o = obs(1);       % Actual angle (theta)
        v = obs(3);       % Target voluntary angle (theta_ref)
        
        % Record trajectories
        log_time(end+1)           = currentTime;
        log_theta_actual(end+1)   = o;
        log_theta_ref(end+1)      = v;
        log_theta_openloop(end+1) = env.OpenLoopTrajectory(currentTime);
        
        t = env.TremorSignal(currentTime);
        
        % Accumulate absolute deviations
        sum_a          = sum_a + abs(env.OpenLoopTrajectory(currentTime) - o);
        sum_t          = sum_t + abs(env.OpenLoopTrajectory(currentTime) - env.VoluntaryTorque(currentTime));
        sum_abs_tremor = sum_abs_tremor + abs(t);
    end
    
    % --- Calculate Tremor Percentage Reduction (R) ---
    if sum_abs_tremor > 0
        R = 1 - (sum_a / sum_t);
    else
        R = 0; 
    end
    
    episodeRewards(ep)    = totalReward;
    episodeReductions(ep) = R * 100;
    
    % PHASE LAG EVALUATION LOGIC
    [phaseLag_tremor_deg, lag_tremor_s]       = computePhaseLag(log_theta_ref, log_theta_actual, env.dt, tremor_freq_hz);
    [phaseLag_voluntary_deg, lag_voluntary_s] = computePhaseLag(log_theta_ref, log_theta_actual, env.dt, voluntary_freq_hz);
    
    avgPhaseLag_deg = mean([abs(phaseLag_tremor_deg), abs(phaseLag_voluntary_deg)]);
    avgPhaseLag_ms  = mean([abs(lag_tremor_s), abs(lag_voluntary_s)]) * 1000;
    
    episodePhaseLagDeg(ep) = avgPhaseLag_deg;
    episodePhaseLagMs(ep)  = avgPhaseLag_ms;
    
    % POWER SPECTRAL DENSITY (PSD) & BAND POWER ANALYSIS
    Fs = 1 / env.dt; % Sampling frequency (40 Hz)
    
    % Compute Welch's Power Spectral Density estimates (mean-detrended)
    [pxx_ol, f_psd]  = pwelch(log_theta_openloop - mean(log_theta_openloop), [], [], [], Fs);
    [pxx_bc, ~]      = pwelch(log_theta_actual - mean(log_theta_actual), [], [], [], Fs);
    [pxx_ref, ~]     = pwelch(log_theta_ref - mean(log_theta_ref), [], [], [], Fs);
    
    % --- PSD QUANTIFICATION: Tremor Band (4-8 Hz) ---
    tremorBand = (f_psd >= 4 & f_psd <= 8);
    
    % Peak attenuation in tremor band (dB)
    peak_ol_dB = max(10*log10(pxx_ol(tremorBand)));
    peak_bc_dB = max(10*log10(pxx_bc(tremorBand)));
    peakAtten_dB = peak_ol_dB - peak_bc_dB;
    
    % Band power reduction (%) using trapezoidal integration
    P_ol_band = trapz(f_psd(tremorBand), pxx_ol(tremorBand));
    P_bc_band = trapz(f_psd(tremorBand), pxx_bc(tremorBand));
    bandPowerReduction_pct = 100 * (1 - P_bc_band / P_ol_band);
    
    episodePeakAtten(ep) = peakAtten_dB;
    episodeBandPower(ep) = bandPowerReduction_pct;
    
    % Print individual episode statistics
    fprintf('Episode %2d/%2d | Reward: %7.2f | Tremor Red (R): %6.2f%% | Phase Lag: %5.2f ms (%5.2f deg) | Band Power Red: %6.2f%%\n', ...
        ep, numEpisodes, totalReward, episodeReductions(ep), avgPhaseLag_ms, avgPhaseLag_deg, bandPowerReduction_pct);
        
    % Plotting (Only plot first episode or during export mode to save speed)
    if ep == 1 || export
        fig_opts = {'Units', 'pixels', 'Position', [100, 100, 800, 450]};
        figure('Name', sprintf('PSD Analysis (Episode %d)', ep), 'Color', 'w', fig_opts{:}); clf;
        
        plot(f_psd, 10*log10(pxx_ol), 'Color', [1 0.5 0], 'LineWidth', 2); hold on;
        plot(f_psd, 10*log10(pxx_bc), 'r-', 'LineWidth', 2);
        plot(f_psd, 10*log10(pxx_ref), 'b--', 'LineWidth', 1.5);
        
        xline(4, 'k:', 'LineWidth', 1.2, 'HandleVisibility', 'off');
        xline(8, 'k:', 'LineWidth', 1.2, 'HandleVisibility', 'off');
        
        xlabel('Frequency (Hz)');
        ylabel('Power Spectral Density (dB/Hz)');
        title('Power Spectral Density (PSD): Without DRL vs With DRL Feedback');
        xlim([0 Fs/2]);
        grid on;
        
        ax = gca;
        ax.Units = 'normalized';
        ax.Position = [0.12 0.15 0.80 0.75];
        legend('Without DRL (Open Loop)', 'With DRL (Closed Loop)', 'Voluntary Reference', 'Location', 'northeast');
        
        if export && ep == 1
            exportgraphics(gcf, 'graphs/wristPSD_DRL.png', 'Resolution', 300, 'Padding', 'figure');
        end
        drawnow;
    end
end

% STATISTICAL CALCULATIONS (MEANS, STD, & 95% CONFIDENCE INTERVALS)
calcStats = @(data) struct( ...
    'mean', mean(data), ...
    'std', std(data), ...
    'ci_low', mean(data) - 1.96 * (std(data) / sqrt(length(data))), ...
    'ci_high', mean(data) + 1.96 * (std(data) / sqrt(length(data))) ...
);

s_rew       = calcStats(episodeRewards);
s_R         = calcStats(episodeReductions);
s_lagDeg    = calcStats(episodePhaseLagDeg);
s_lagMs     = calcStats(episodePhaseLagMs);
s_peakAtten = calcStats(episodePeakAtten);
s_bandPower = calcStats(episodeBandPower);

% PRINT FINAL AGGREGATE SUMMARY
fprintf('\n=============================================================\n');
fprintf('                FINAL DRL RUN STATISTICS                    \n');
fprintf('=============================================================\n');
fprintf('Number of Evaluation Trials: %d\n', numEpisodes);
fprintf('-------------------------------------------------------------\n');
fprintf('Mean Total Reward           : %.4f (std: ±%.4f)\n', s_rew.mean, s_rew.std);
fprintf('Reward 95%% CI               : [%.4f, %.4f]\n', s_rew.ci_low, s_rew.ci_high);
fprintf('-------------------------------------------------------------\n');
fprintf('Mean Tremor Reduction (R)   : %.2f%% (std: ±%.2f%%)\n', s_R.mean, s_R.std);
fprintf('Tremor Reduction 95%% CI     : [%.2f%%, %.2f%%]\n', s_R.ci_low, s_R.ci_high);
fprintf('-------------------------------------------------------------\n');
fprintf('Mean Phase Lag (Degrees)    : %.2f deg (std: ±%.2f deg)\n', s_lagDeg.mean, s_lagDeg.std);
fprintf('Phase Lag (deg) 95%% CI      : [%.2f deg, %.2f deg]\n', s_lagDeg.ci_low, s_lagDeg.ci_high);
fprintf('-------------------------------------------------------------\n');
fprintf('Mean Phase Lag (Time)       : %.2f ms (std: ±%.2f ms)\n', s_lagMs.mean, s_lagMs.std);
fprintf('Phase Lag (ms) 95%% CI       : [%.2f ms, %.2f ms]\n', s_lagMs.ci_low, s_lagMs.ci_high);
fprintf('-------------------------------------------------------------\n');
fprintf('Mean Tremor Peak Atten.     : %.2f dB (std: ±%.2f dB)\n', s_peakAtten.mean, s_peakAtten.std);
fprintf('Peak Atten. 95%% CI          : [%.2f dB, %.2f dB]\n', s_peakAtten.ci_low, s_peakAtten.ci_high);
fprintf('-------------------------------------------------------------\n');
fprintf('Mean Tremor-Band Power Red. : %.2f%% (std: ±%.2f%%)\n', s_bandPower.mean, s_bandPower.std);
fprintf('Band Power Red. 95%% CI      : [%.2f%%, %.2f%%]\n', s_bandPower.ci_low, s_bandPower.ci_high);
fprintf('=============================================================\n');


% LOCAL FUNCTIONS
function [phaseLagDeg, lagTime] = computePhaseLag(refSignal, testSignal, dt, freqHz)
    % Computes phase lag (deg) and latency (s) between reference and test signal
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
    lagTime = phaseDiffRad / w;   % [seconds]
end