%% runImitationPolicy.m
%
% Runs the behavioral-cloning pretrained network (from pretrainImitation.m)
% directly against the REAL deepRLEnvironment -- not the standalone plant
% simulation used inside pretrainImitation.m's own evaluation section.
%
% This is useful as a sanity check that the pretrained policy behaves
% consistently once wired through the actual environment class (same
% reward function, same reset/step logic, same live plots you already use
% for RL training), before ever touching rlTD3Agent.
%
% Uses the environment's own built-in live plots (updatePlot/
% updateTorquePlot are called automatically inside env.step()), so no
% separate plotting code is needed here -- just drive the network's
% actions into the environment and let it visualize itself as usual.

clear; clc;

%% ---- Config ----
pretrainedFile = 'pretrainedActorBC.mat';
numEpisodes    = 10;     % how many episodes to run/visualize
pauseBetweenEpisodes = 1.0;   % seconds to hold each finished episode's plot

%% ---- Physical parameters (must match pretrainImitation.m / deepRLEnvironment) ----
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
env.ForceZeroControl = false;   % make sure we're actually applying the network's actions
env.PlotPauseSeconds = pauseBetweenEpisodes;

% Sanity check: BC pretraining's tauMax should match the environment's
% actual action bound, or the network's output scale will be wrong when
% applied here.
actInfo = getActionInfo(env);
if abs(tauMax_bc - actInfo.UpperLimit) > 1e-6
    warning(['tauMax mismatch: BC pretraining used %.4f, environment uses %.4f. ' ...
        'Network torque output will be scaled incorrectly.'], ...
        tauMax_bc, actInfo.UpperLimit);
end

%% ---- Run episodes ----
episodeRewards = zeros(1, numEpisodes);

for ep = 1:numEpisodes
    obs = reset(env);   % [theta; theta_dot; theta_ref; theta_ref_dot], generates new random episode signals
    isDone = false;
    totalReward = 0;
    stepCount = 0;

    while ~isDone
        % Normalize observation the same way it was normalized during BC
        % training, then query the network for its action.
        obsNorm = (obs - obsLow) ./ (obsHigh - obsLow);
        obsDL = dlarray(obsNorm, 'CB');
        action = double(extractdata(forward(net, obsDL))) * tauMax_bc;

        [obs, reward, isDone, ~] = step(env, action);

        totalReward = totalReward + reward;
        stepCount = stepCount + 1;
    end

    episodeRewards(ep) = totalReward;
    fprintf('Episode %d/%d | Total reward: %.4f | Steps: %d | Avg reward so far: %.4f\n', ...
        ep, numEpisodes, totalReward, stepCount, mean(episodeRewards(1:ep)));
end

fprintf('\nDone. Mean reward over %d episodes: %.4f (std: %.4f)\n', ...
    numEpisodes, mean(episodeRewards), std(episodeRewards));