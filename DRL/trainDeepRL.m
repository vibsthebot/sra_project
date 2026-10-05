%% trainDeepRL.m
% Unified training script for the wrist-tremor suppression TD3 agent.
% Injects the pretrained Behavioral Cloning model weights and executes
% the curriculum training loop with multi-critic handling.

clear; clc; close all;

%% 1. Define Physical and Environment Parameters
fprintf('Configuring environment parameters...\n');
p.m  = 0.43;    % effective hand mass [kg]
p.l  = 0.18;    % effective moment arm to hand CoM [m]
p.g  = 9.8;     % gravity [m/s^2]
p.J  = 0.01;    % wrist+hand inertia [kg*m^2]
p.k0 = -0.4;    % linear elastic stiffness [N*m/rad]
p.k1 = -0.2;    % damping [N*m*s/rad]
p.k2 = 0.5;     % nonlinear coefficient [N*m]
p.k3 = -1.3;    % nonlinear stiffening rate [1/rad]

% Instantiate the custom Reinforcement Learning environment wrapper
env = deepRLEnvironment(p);

%% 2. Initialize or Load Pretrained Agent Policy
bcAgentPath = 'savedAgents/initialized_bc_td3_agent.mat';

if exist(bcAgentPath, 'file')
    fprintf('SUCCESS: Found pretrained Behavioral Cloning agent. Loading weights...\n');
    load(bcAgentPath, 'agent');
else
    fprintf('WARNING: No pretrained agent found at "%s".\n', bcAgentPath);
    fprintf('Falling back to a cold-start initialization with random weights.\n');
    agent = TD3AgentdeepRL(env); 
end

%% 3. Customize Agent Exploration and Hyperparameters for Fine-Tuning
agentOptions = agent.AgentOptions;

% --- FIX 1: Adjust exploration bounds in correct structural order ---
% Set the Minimum limit FIRST so that setting the higher baseline 
% value does not trigger the internal boundary validation warning.
agentOptions.ExplorationModel.StandardDeviationMin = 0.005;
agentOptions.ExplorationModel.StandardDeviation = 0.03; 
agentOptions.ExplorationModel.StandardDeviationDecayRate = 1e-5;

agentOptions.MiniBatchSize = 256;
agentOptions.DiscountFactor = 0.99;
agentOptions.ExperienceBufferLength = 1e6;

% Adjust Actor learning rate (scalar object assignment)
agentOptions.ActorOptimizerOptions.LearnRate = 5e-5;   

% --- FIX 2: Handle Multi-Critic Object Array Layer Assignments ---
% Loop through both critics to assign their learning rates cleanly
numCritics = numel(agentOptions.CriticOptimizerOptions);
fprintf('Configuring optimization settings across %d internal Critic networks...\n', numCritics);
for idx = 1:numCritics
    agentOptions.CriticOptimizerOptions(idx).LearnRate = 1e-3;
end

% Re-assign modified options back to the agent object instance
agent.AgentOptions = agentOptions;

%% 4. Define Reinforcement Learning Training Options
stepsPerEp = env.MaxSteps; 

% --- Phase 1: Critic-Only Warmup Options ---
phase1Episodes = 10;
trainOptsPhase1 = rlTrainingOptions(...
    'MaxEpisodes', phase1Episodes, ...
    'MaxStepsPerEpisode', stepsPerEp, ...
    'ScoreAveragingWindowLength', 10, ...
    'Plots', 'none', ...
    'Verbose', true);

% --- Phase 2: Full Fine-Tuning Options ---
totalEpisodes = 1000;
trainOptsPhase2 = rlTrainingOptions(...
    'MaxEpisodes', totalEpisodes - phase1Episodes, ...
    'MaxStepsPerEpisode', stepsPerEp, ...
    'ScoreAveragingWindowLength', 20, ...
    'Plots', 'none', ...
    'Verbose', true);


%% 5. Execute Curriculum Optimization Loop
fprintf('\n==================================================\n');
fprintf('   PHASE 1: FREEZING ACTOR (CRITIC WARMUP)        \n');
fprintf('==================================================\n');

% Freeze the Actor by stripping its learning rate
agentOptions = agent.AgentOptions;
agentOptions.ActorOptimizerOptions.LearnRate = 0; 
agent.AgentOptions = agentOptions;

% Environment setup for Phase 1
env.CurriculumStage = 3; 
env.ForceZeroControl = false;

% Run Phase 1 training (Critic updates its weights using Actor's fixed policy)
statsPhase1 = train(agent, env, trainOptsPhase1);


fprintf('\n==================================================\n');
fprintf('   PHASE 2: UNFREEZING ACTOR (FINE-TUNING AMPLITUDE)\n');
fprintf('==================================================\n');
env.CurriculumStage = 3; 
% Unfreeze the Actor and restore its fine-tuning learning rate
agentOptions = agent.AgentOptions;
agentOptions.ActorOptimizerOptions.LearnRate = 5e-5; 
agent.AgentOptions = agentOptions;
% Run Phase 2 training seamlessly picking up where Phase 1 left off
trainingStats = train(agent, env, trainOptsPhase2);%% 6. Archive Optimized Final Model Weights
if ~exist('savedAgents', 'dir')
    mkdir('savedAgents');
end

finalAgentPath = 'savedAgents/final_optimized_td3_agent.mat';
save(finalAgentPath, 'agent', 'trainingStats');
fprintf('\nTraining phase complete! Final optimized agent archived at "%s".\n', finalAgentPath);