%% runPretrainedAgent.m
% Evaluation script to load an archived TD3 agent, execute a closed-loop
% simulation run, and visualize tracking accuracy and torque outputs.

clear; clc; close all;

%% 1. Define Physical and Environment Parameters
fprintf('Configuring evaluation environment...\n');
p.m  = 0.43; p.l = 0.18; p.g = 9.8; p.J = 0.01;
p.k0 = -0.4; p.k1 = -0.2; p.k2 = 0.5; p.k3 = -1.3;

% Instantiate the custom environment wrapper
env = deepRLEnvironment(p);
dt = 1/40;
nSteps = env.MaxSteps;

%% 2. Load the Trained Agent Model
% Change this path to 'savedAgents/initialized_bc_td3_agent.mat' if you want 
% to test the raw imitation network performance before full RL tuning!
agentPath = 'pretrainedActorBC.mat';

if ~exist(agentPath, 'file')
    error('Could not find trained agent at "%s". Make sure your training script saved successfully.', agentPath);
end

fprintf('Loading trained TD3 model from "%s"...\n', agentPath);
load(agentPath, 'agent');

%% 3. Configure Evaluation Conditions (Stage 3 Verification)
% Force Stage 3 to ensure a brand-new random trajectory and phase profile 
% that the networks did not see during training loops.
env.CurriculumStage = 3; 
env.ForceZeroControl = false; 

%% 4. Execute the Simulation Rollout
fprintf('Running evaluation episode...\n');
obs = reset(env);

% Pre-allocate diagnostic arrays for clean charting
timeTrace      = zeros(1, nSteps-1);
thetaRef       = zeros(1, nSteps-1);
thetaActual    = zeros(1, nSteps-1);
controlTorque  = zeros(1, nSteps-1);
tremorTorque   = zeros(1, nSteps-1);

totalReward = 0;

for step = 1:nSteps-1
    t_now = (step - 1) * dt;
    
    % Query the optimal deterministic policy choice (strip exploration noise)
    action = getAction(agent, {obs});
    actionVal = action{1};
    
    % Step the plant physics engine forward
    [nextObs, reward, isDone, ~] = env.step(actionVal);
    totalReward = totalReward + reward;
    
    % Parse internal environment properties for graphing
    timeTrace(step)     = t_now;
    thetaRef(step)      = obs(3);     % theta_ref is the 3rd index in the observation vector
    thetaActual(step)   = obs(1);     % theta is the 1st index
    controlTorque(step) = actionVal;
    tremorTorque(step)  = env.TremorSignal(t_now);
    
    obs = nextObs;
    if isDone
        break;
    end
end

fprintf('\nEvaluation Summary:\n');
fprintf('-------------------\n');
fprintf('Total Accumulative Episode Reward: %.4f\n', totalReward);

%% 5. Generate Performance Visualization Plots
figure('Name', 'TD3 Agent Evaluation: Performance Analysis', 'NumberTitle', 'off', 'Position', [100, 100, 900, 650]);

% --- Top Subplot: Joint Angle Reference Tracking ---
subplot(2,1,1);
plot(timeTrace, thetaRef, '--b', 'LineWidth', 1.5, 'DisplayName', 'Reference \theta_{ref}');
hold on;
plot(timeTrace, thetaActual, '-r', 'LineWidth', 1.5, 'DisplayName', 'Actual Wrist position \theta');
xlabel('Time (s)');
ylabel('Angle (rad)');
title('Closed-Loop Target Trajectory Tracking');
legend('Location', 'best');
grid on;

% --- Bottom Subplot: Disturbance Rejection Torque Analysis ---
subplot(2,1,2);
plot(timeTrace, tremorTorque, ':', 'Color', [0.85 0.33 0.10], 'LineWidth', 1.2, 'DisplayName', 'Tremor Disturbance');
hold on;
plot(timeTrace, controlTorque, '-', 'Color', [0 0.45 0.74], 'LineWidth', 1.5, 'DisplayName', 'Agent Control Output');
xlabel('Time (s)');
ylabel('Torque (N\cdotm)');
title('Tremor Disturbance Cancellation Performance');
legend('Location', 'best');
grid on;