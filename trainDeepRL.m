%% trainDeepRL.m
% Sets up environment, agent, and runs curriculum training

% Physical parameters -- wrist plant model
m  = 0.43;    % effective hand mass [kg]
l  = 0.18;    % effective moment arm to hand CoM [m]
g  = 9.8;     % gravity [m/s^2]
J  = 0.01;    % wrist+hand inertia [kg*m^2]
k0 = -0.4;    % linear elastic stiffness [N*m/rad]
k1 = -0.2;    % damping [N*m*s/rad]
k2 = 0.5;     % nonlinear (soft-tissue stiffening) coefficient [N*m]
k3 = -1.3;    % nonlinear stiffening rate [1/rad]

p.m = m; p.l = l; p.g = g; p.J = J;
p.k0 = k0; p.k1 = k1; p.k2 = k2; p.k3 = k3;

%% 1. Define the clean reference trajectory and generate tremor
dt = 1/40;
T  = 10;                     % FIXED: Must be 10s to span MaxSteps * dt (400 * 1/40 = 10s)
mag = 0.6;                   % Tremor magnitude scale
t_data = (0:dt:T)';

theta_base_vals = generateWristTrajectory(t_data);
[tau_est, thetadot_est, ~] = positionToTorque(t_data, theta_base_vals, p);
tau_voluntary_signal = @(tq) interp1(t_data, tau_est, tq, 'pchip', 'extrap');
tau_tremor_signal = generateWristTremor(t_data, mag);

%% 2. Create and configure the environment
env = deepRLEnvironment(p);
env.ReferenceTrajectory = @(t) interp1(t_data, theta_base_vals, t, 'pchip', 'extrap');   
env.TremorSignal = @(t) interp1(t_data, tau_tremor_signal, t, 'pchip', 'extrap');    
env.VoluntaryTorque = tau_voluntary_signal;

%% 3. Validate the environment
validateEnvironment(env)

%% 4. Create the TD3 agent
agent = TD3AgentdeepRL(env);

%% Sanity Check
obs = reset(env);
action = getAction(agent, {obs});
disp('Initial Sanity Action Output:');
disp(action);

%% 5. Curriculum Training Loop
% We define max episodes per stage and target average rewards to progress.
% Because rewards are scaled down by /100 in the env, targets are tight fractions.
stageMaxEpisodes = [150, 200, 300];       % Max episodes allowed per stage block
rewardThresholds = [0.0, 0.0, 0.0]; % Dynamic baseline targets to graduate stages

% Ensure root directory for saved agents exists
if ~exist('savedAgents', 'dir')
    mkdir('savedAgents');
end

for stage = 1:3
    fprintf('\n=========================================\n');
    fprintf('     STARTING CURRICULUM STAGE %d       \n', stage);
    fprintf('=========================================\n');
    
    % Update environment internal stage flag
    env.CurriculumStage = stage;
    
    % Configure specific training options for this phase
    trainOpts = rlTrainingOptions();
    trainOpts.MaxEpisodes = stageMaxEpisodes(stage);
    trainOpts.MaxStepsPerEpisode = 400;
    trainOpts.Plots = 'none';
    trainOpts.Verbose = true;
    
    % Early Graduation Setup
    trainOpts.StopTrainingCriteria = 'AverageReward'; 
    trainOpts.StopTrainingValue = rewardThresholds(stage);
    
    % Automatic Saving Strategy
    trainOpts.SaveAgentCriteria = 'EpisodeReward'; 
    trainOpts.SaveAgentValue = rewardThresholds(stage);                 
    trainOpts.SaveAgentDirectory = sprintf('savedAgents/Stage%d', stage);  
    
    % Train the agent. Passing 'agent' carries over weights between stages!
    trainingStats = train(agent, env, trainOpts);
    
    % Evaluate if it graduated natively or timed out
    finalAvgReward = trainingStats.AverageReward(end);
    if finalAvgReward >= rewardThresholds(stage)
        fprintf('\n>>> Success! Stage %d Mastered. Escalating to Stage %d...\n', stage, stage+1);
    else
        fprintf('\n>>> Warning: Stage %d complete but did not hit target. Forcing advancement.\n', stage);
    end
end

fprintf('\nFull Curriculum Run Complete!\n');
