%% runImitationPolicy.m
%
% Runs the behavioral-cloning pretrained network directly against the
% REAL deepRLEnvironment, calculates the Tremor Percentage Reduction (R),
% and computes/plots Power Spectral Density (PSD) analysis.
clear; clc;

%% ---- Config ----
pretrainedFile = 'pretrainedActorBC.mat';
numEpisodes    = 1;     
pauseBetweenEpisodes = 1.0;   
export = true; % Toggle exporting PSD graph

if export && ~exist('graphs', 'dir')
    numEpisodes = 1;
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

%% ---- Run episodes ----
episodeRewards = zeros(1, numEpisodes);
episodeReductions = zeros(1, numEpisodes); % Array to store R per episode

for ep = 1:numEpisodes
    rng(ep);
    obs = reset(env, ep);   
    isDone = false;
    totalReward = 0;
    stepCount = 0;
    
    % --- Initialize metric accumulators ---
    sum_abs_error = 0;   % Accumulates sum(|o - v|)
    sum_abs_tremor = 0;  % Accumulates sum(|t|)
    sum_tot_error = 0;
    sum_a = 0;
    sum_t = 0;
    
    % --- Initialize trajectory logs for PSD computation ---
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
        
        % Record trajectories for spectral analysis
        log_time(end+1)           = currentTime;
        log_theta_actual(end+1)   = o;
        log_theta_ref(end+1)      = v;
        log_theta_openloop(end+1) = env.OpenLoopTrajectory(currentTime);
        
        t = env.TremorSignal(currentTime);
        
        % Accumulate absolute deviations
        sum_abs_error  = sum_abs_error + abs((env.OpenLoopTrajectory(currentTime) - o)/(env.OpenLoopTrajectory(currentTime) - env.VoluntaryTorque(currentTime)));
        sum_tot_error  = sum_tot_error + abs(abs(t)-abs(action))/abs(t);
        sum_a          = sum_a + abs(env.OpenLoopTrajectory(currentTime) - o);
        sum_t          = sum_t + abs(env.OpenLoopTrajectory(currentTime) - env.VoluntaryTorque(currentTime));
        sum_abs_tremor = sum_abs_tremor + abs(t);
    end
    
    % --- Calculate Tremor Percentage Reduction (R) ---
    if sum_abs_tremor > 0
        R = 1 - (sum_a/sum_t);
    else
        R = 0; 
    end
    
    episodeRewards(ep)    = totalReward;
    episodeReductions(ep) = R * 100;
    
    fprintf('Episode %2d/%2d | Reward: %7.2f | Steps: %d | Tremor Reduction (R): %6.2f%%\n', ...
        ep, numEpisodes, totalReward, stepCount, episodeReductions(ep));
        
    % =========================================================================
    % POWER SPECTRAL DENSITY (PSD) ANALYSIS
    % =========================================================================
    Fs = 1 / env.dt; % Sampling frequency (40 Hz)
    
    % Compute Welch's Power Spectral Density estimates (mean-detrended)
    [pxx_ol, f_psd]  = pwelch(log_theta_openloop - mean(log_theta_openloop), [], [], [], Fs);
    [pxx_bc, ~]      = pwelch(log_theta_actual - mean(log_theta_actual), [], [], [], Fs);
    [pxx_ref, ~]     = pwelch(log_theta_ref - mean(log_theta_ref), [], [], [], Fs);
    
    fig_opts = {'Units', 'pixels', 'Position', [100, 100, 800, 450]};
    figure('Name', sprintf('PSD Analysis (Episode %d)', ep), 'Color', 'w', fig_opts{:}); clf;
    
    plot(f_psd, 10*log10(pxx_ol), 'Color', [1 0.5 0], 'LineWidth', 2); hold on;
    plot(f_psd, 10*log10(pxx_bc), 'r-', 'LineWidth', 2);
    plot(f_psd, 10*log10(pxx_ref), 'b--', 'LineWidth', 1.5);
    
    % Highlight typical tremor frequency band (4 - 8 Hz)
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
    if export
        exportgraphics(gcf, sprintf('graphs/wristPSD_DRL.png'), 'Resolution', 300, 'Padding', 'figure');
    end
    drawnow;
end

% --- CALCULATE STATS AND 95% CONFIDENCE INTERVAL ---
mean_R = mean(episodeReductions);
std_R = std(episodeReductions);
sem_R = std_R / sqrt(numEpisodes);
margin_of_error_R = 1.96 * sem_R;
ci_lower_R = mean_R - margin_of_error_R;
ci_upper_R = mean_R + margin_of_error_R;

mean_rew = mean(episodeRewards);
std_rew = std(episodeRewards);
sem_rew = std_rew / sqrt(numEpisodes);
margin_of_error_rew = 1.96 * sem_rew;
ci_lower_rew = mean_rew - margin_of_error_rew;
ci_upper_rew = mean_rew + margin_of_error_rew;

fprintf('\n======================= FINAL RESULTS =======================\n');
fprintf('Mean Reward over %d episodes: %.4f (std: %.4f)\n', ...
    numEpisodes, mean_rew, std_rew);
fprintf('Reward 95%% CI              : [%.4f, %.4f]\n', ...
    ci_lower_rew, ci_upper_rew);
fprintf('-------------------------------------------------------------\n');
fprintf('Mean Tremor Reduction (R)  : %.2f%% (std: %.2f%%)\n', ...
    mean_R, std_R);
fprintf('Tremor Reduction 95%% CI    : [%.2f%%, %.2f%%]\n', ...
    ci_lower_R, ci_upper_R);
fprintf('=============================================================\n');