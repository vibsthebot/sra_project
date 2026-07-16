%% runImitationPolicy.m
%
% Runs the behavioral-cloning pretrained network directly against the
% REAL deepRLEnvironment and calculates the Tremor Percentage Reduction (R).
clear; clc;
%% ---- Config ----
pretrainedFile = 'pretrainedActorBC.mat';
numEpisodes    = 50;     
pauseBetweenEpisodes = 1.0;   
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
    obs = reset(env);   
    isDone = false;
    totalReward = 0;
    stepCount = 0;
    
    % --- Initialize metric accumulators ---
    sum_abs_error = 0;   % Accumulates sum(|o - v|)
    sum_abs_tremor = 0;  % Accumulates sum(|t|)
    sum_tot_error = 0;
    sum_a = 0;
    sum_t = 0;
    
    while ~isDone
        % Normalize observation and query network
        obsNorm = (obs - obsLow) ./ (obsHigh - obsLow);
        obsDL = dlarray(obsNorm, 'CB');
        
        % Note: Using updated single-output forward syntax for dlnetwork
        action = double(extractdata(forward(net, obsDL))) * tauMax_bc;
        
        [obs, reward, isDone, ~] = step(env, action);
        totalReward = totalReward + reward;
        stepCount = stepCount + 1;
        currentTime = stepCount * env.dt;
        
        % --- Extract Trajectory Values from the observation vector ---
        % obs = [theta; theta_dot; theta_ref; theta_ref_dot]
        o = obs(1);       % Actual angle (theta)
        v = obs(3);       % Target voluntary angle (theta_ref)
        
        % For the tremor torque, pull it from the environment's internal property.
        % If 'CurrentTremor' also errors out, use: t = env.TremorTable(env.StepCount); 
        % or check your environment file for the exact name of the disturbance property.
        t = env.TremorSignal(currentTime);
        
        % Accumulate absolute deviations for the final equation calculation
        sum_abs_error  = sum_abs_error + abs((env.OpenLoopTrajectory(currentTime) - o)/(env.OpenLoopTrajectory(currentTime) - env.VoluntaryTorque(currentTime)));
        sum_tot_error = sum_tot_error + abs(abs(t)-abs(action))/abs(t);
        sum_a = sum_a + abs(env.OpenLoopTrajectory(currentTime) - o);
        sum_t = sum_t + abs(env.OpenLoopTrajectory(currentTime) - env.VoluntaryTorque(currentTime));
        sum_abs_tremor = sum_abs_tremor + abs(t);
        num = abs(o - env.ReferenceTrajectory(currentTime));
        den = abs(env.OpenLoopTrajectory(currentTime) - env.ReferenceTrajectory(currentTime));
    end
    % --- Calculate Tremor Percentage Reduction (R) ---
    if sum_abs_tremor > 0
        R = 1 - (sum_a/sum_t);
    else
        R = 0; % Edge case safety: avoid dividing by zero if tremor is inactive
    end
    
    episodeRewards(ep) = totalReward;
    episodeReductions(ep) = R * 100; % Convert to a clean percentage string
    
    fprintf('Episode %2d/%2d | Reward: %7.2f | Steps: %d | Tremor Reduction (R): %6.2f%%\n', ...
        ep, numEpisodes, totalReward, stepCount, episodeReductions(ep));
end

% --- CALCULATE STATS AND 95% CONFIDENCE INTERVAL ---
mean_R = mean(episodeReductions);
std_R = std(episodeReductions);

% Standard Error of the Mean (SEM)
sem_R = std_R / sqrt(numEpisodes);

% Margin of error using normal distribution approximation (z* = 1.96)
margin_of_error_R = 1.96 * sem_R;
ci_lower_R = mean_R - margin_of_error_R;
ci_upper_R = mean_R + margin_of_error_R;

% Reward stats (optional confidence interval)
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