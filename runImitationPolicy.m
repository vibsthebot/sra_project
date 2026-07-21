%% runImitationPolicy.m
%
% Runs the behavioral-cloning pretrained network directly against the
% REAL deepRLEnvironment and calculates the Tremor Percentage Reduction (R)
% and Phase Lag statistics.

clear; clc;

%% ---- Config ----
pretrainedFile = 'pretrainedActorBC.mat';
numEpisodes    = 50;     
pauseBetweenEpisodes = 1.0;   

% Evaluation Frequencies for Phase Lag
tremor_freq_hz    = 8;
voluntary_freq_hz = 1;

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
episodeRewards      = zeros(1, numEpisodes);
episodeReductions   = zeros(1, numEpisodes); % Array to store R per episode
PhaseLag_results    = zeros(1, numEpisodes); % Phase lag in degrees
PhaseLagMs_results  = zeros(1, numEpisodes); % Phase lag in milliseconds

for ep = 1:numEpisodes
    rng(ep);
    obs = reset(env);   
    isDone = false;
    totalReward = 0;
    stepCount = 0;
    
    % --- Initialize metric accumulators ---
    sum_abs_error  = 0;   % Accumulates sum(|o - v|)
    sum_abs_tremor = 0;  % Accumulates sum(|t|)
    sum_tot_error  = 0;
    sum_a          = 0;
    sum_t          = 0;
    
    % Signals for phase lag calculation
    ref_signal_ep  = zeros(env.MaxSteps, 1);
    out_signal_ep  = zeros(env.MaxSteps, 1);
    
    while ~isDone
        % Normalize observation and query network
        obsNorm = (obs - obsLow) ./ (obsHigh - obsLow);
        obsDL = dlarray(obsNorm, 'CB');
        
        % Query single-output forward syntax for dlnetwork
        action = double(extractdata(forward(net, obsDL))) * tauMax_bc;
        
        [obs, reward, isDone, ~] = step(env, action);
        totalReward = totalReward + reward;
        stepCount = stepCount + 1;
        currentTime = stepCount * env.dt;
        
        % --- Extract Trajectory Values from the observation vector ---
        % obs = [theta; theta_dot; theta_ref; theta_ref_dot]
        o = obs(1);       % Actual angle (theta)
        v = obs(3);       % Target voluntary angle (theta_ref)
        
        ref_signal_ep(stepCount) = v;
        out_signal_ep(stepCount) = o;
        
        t = env.TremorSignal(currentTime);
        
        % Accumulate absolute deviations
        sum_abs_error  = sum_abs_error + abs((env.OpenLoopTrajectory(currentTime) - o)/(env.OpenLoopTrajectory(currentTime) - env.VoluntaryTorque(currentTime)));
        sum_tot_error  = sum_tot_error + abs(abs(t)-abs(action))/abs(t);
        sum_a          = sum_a + abs(env.OpenLoopTrajectory(currentTime) - o);
        sum_t          = sum_t + abs(env.OpenLoopTrajectory(currentTime) - env.VoluntaryTorque(currentTime));
        sum_abs_tremor = sum_abs_tremor + abs(t);
    end
    
    % Trim stored signal vectors to actual step count reached
    ref_signal_ep = ref_signal_ep(1:stepCount);
    out_signal_ep = out_signal_ep(1:stepCount);
    
    % --- Calculate Tremor Percentage Reduction (R) ---
    if sum_abs_tremor > 0
        R = 1 - (sum_a/sum_t);
    else
        R = 0; % Edge case safety: avoid dividing by zero if tremor is inactive
    end
    
    % --- Calculate Phase Lag ---
    [phaseLag_tremor_deg, lag_tremor_s]    = computePhaseLag(ref_signal_ep, out_signal_ep, env.dt, tremor_freq_hz);
    [phaseLag_voluntary_deg, lag_voluntary_s] = computePhaseLag(ref_signal_ep, out_signal_ep, env.dt, voluntary_freq_hz);
    
    avgPhaseLag_deg = mean([abs(phaseLag_tremor_deg), abs(phaseLag_voluntary_deg)]);
    avgPhaseLag_ms  = mean([abs(lag_tremor_s), abs(lag_voluntary_s)]) * 1000;
    
    % Store evaluation metrics
    episodeRewards(ep)    = totalReward;
    episodeReductions(ep) = R * 100;
    PhaseLag_results(ep)  = avgPhaseLag_deg;
    PhaseLagMs_results(ep)= avgPhaseLag_ms;
    
    fprintf('Episode %2d/%2d | Reward: %7.2f | Steps: %d | Tremor Reduction (R): %6.2f%% | Phase Lag: %5.2f ms (%5.2f deg)\n', ...
        ep, numEpisodes, totalReward, stepCount, episodeReductions(ep), avgPhaseLag_ms, avgPhaseLag_deg);
end

%% ---- CALCULATE STATS AND 95% CONFIDENCE INTERVAL ----
% Tremor Reduction Stats
mean_R = mean(episodeReductions);
std_R  = std(episodeReductions);
sem_R  = std_R / sqrt(numEpisodes);
margin_of_error_R = 1.96 * sem_R;
ci_lower_R = mean_R - margin_of_error_R;
ci_upper_R = mean_R + margin_of_error_R;

% Reward Stats
mean_rew = mean(episodeRewards);
std_rew  = std(episodeRewards);
sem_rew  = std_rew / sqrt(numEpisodes);
margin_of_error_rew = 1.96 * sem_rew;
ci_lower_rew = mean_rew - margin_of_error_rew;
ci_upper_rew = mean_rew + margin_of_error_rew;

% Phase Lag Stats (deg)
mean_PhaseLag = mean(PhaseLag_results);
std_PhaseLag  = std(PhaseLag_results);
sem_PhaseLag  = std_PhaseLag / sqrt(numEpisodes);
margin_of_error_PhaseLag = 1.96 * sem_PhaseLag;
ci_lower_PhaseLag = mean_PhaseLag - margin_of_error_PhaseLag;
ci_upper_PhaseLag = mean_PhaseLag + margin_of_error_PhaseLag;

% Phase Lag Stats (ms)
mean_PhaseLagMs = mean(PhaseLagMs_results);
std_PhaseLagMs  = std(PhaseLagMs_results);
sem_PhaseLagMs  = std_PhaseLagMs / sqrt(numEpisodes);
margin_of_error_PhaseLagMs = 1.96 * sem_PhaseLagMs;
ci_lower_PhaseLagMs = mean_PhaseLagMs - margin_of_error_PhaseLagMs;
ci_upper_PhaseLagMs = mean_PhaseLagMs + margin_of_error_PhaseLagMs;

fprintf('\n======================= FINAL RESULTS =======================\n');
fprintf('Number of Episodes        : %d\n', numEpisodes);
fprintf('Mean Reward               : %.4f (std: %.4f)\n', mean_rew, std_rew);
fprintf('Reward 95%% CI             : [%.4f, %.4f]\n', ci_lower_rew, ci_upper_rew);
fprintf('-------------------------------------------------------------\n');
fprintf('Mean Tremor Reduction (R) : %.2f%% (std: %.2f%%)\n', mean_R, std_R);
fprintf('Tremor Reduction 95%% CI   : [%.2f%%, %.2f%%]\n', ci_lower_R, ci_upper_R);
fprintf('-------------------------------------------------------------\n');
fprintf('Mean Average Phase Lag    : %.2f deg (std: %.2f deg)\n', mean_PhaseLag, std_PhaseLag);
fprintf('Phase Lag 95%% CI (deg)    : [%.2f deg, %.2f deg]\n', ci_lower_PhaseLag, ci_upper_PhaseLag);
fprintf('-------------------------------------------------------------\n');
fprintf('Mean Average Phase Lag    : %.2f ms (std: %.2f ms)\n', mean_PhaseLagMs, std_PhaseLagMs);
fprintf('Phase Lag 95%% CI (ms)     : [%.2f ms, %.2f ms]\n', ci_lower_PhaseLagMs, ci_upper_PhaseLagMs);
fprintf('=============================================================\n');

%% ---- Local Functions ----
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
    lagTime     = phaseDiffRad / w;   % [s]
end