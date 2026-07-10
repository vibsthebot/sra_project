%% trainDeepRL.m
% Sets up environment, agent, and runs training

%% 1. Define the clean reference trajectory and generate tremor
% <-- CHANGED: replaced load() calls with actual trajectory + addTremor generation
dataDir = fileparts(mfilename('fullpath'));

f_base = @(t) sin(t);        % <-- PLACEHOLDER: replace with your actual clean reference motion function
dt = 0.01;
T  = 10;                      % must cover MaxSteps*dt (1000*0.01 = 10) — matches env.MaxSteps
mag = 0.3;                      % <-- PLACEHOLDER: tremor magnitude scale

t_data = (0:dt:T)';
theta_base_vals = f_base(t_data);

% Isolate just the involuntary tremor component (angle-domain)

tau_tremor_signal = generateWristTremor(t_data, mag);

%% 2. Create and configure the environment
env = deepRLEnvironment();
env.ReferenceTrajectory = @(t) interp1(t_data, theta_base_vals, t);   % <-- CHANGED: clean trajectory, agent tracks this
env.TremorSignal = @(t) interp1(t_data, tau_tremor_signal, t);    % <-- CHANGED: torque disturbance, not angle data
env.VoluntaryTorque = @(t) 0;

%% 3. Validate the environment
validateEnvironment(env)

%% 4. Create the TD3 agent
agent = TD3AgentdeepRL(env);

%% Sanity Check
obs = reset(env);
action = getAction(agent, {obs});
disp(action)

%% 5. Train
trainOpts = rlTrainingOptions(...
    'MaxEpisodes', 50, ...        % 50 just to test it out, increase more later for actual RL training
    'MaxStepsPerEpisode', env.MaxSteps, ... % matches max steps of environment
    'ScoreAveragingWindowLength', 10, ...   % smooths the reward curve over last 10 episodes to reduce noise
    'StopTrainingCriteria', 'EpisodeCount', ...   % training will only stop after set value
    'StopTrainingValue', 50, ...                   % stop only after all 50 episodes, matching MaxEpisodes
    'Verbose', true, ...    % 'Verbose' prints progress to Command Window
    'Plots', 'training-progress'); % MATLAB built-in reward v episode plot

trainingStats = train(agent, env, trainOpts);

% later set a StopTrainingValue based on reward function values
% that will look something like this:
% 'StopTrainingCriteria', 'AverageReward', ...
% 'StopTrainingValue', <some_number_based_on_what_you_observe>, ...

% reward values will initially be between like -2000 and -800 but
% in later episodes it should get closer to around -300 to -100
% reward value closer to 0 = better tracking