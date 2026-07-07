%% trainDeepRL.m
% Sets up environment, agent, and runs training

%% 1. Define the clean reference trajectory and generate tremor
% <-- CHANGED: replaced load() calls with actual trajectory + addTremor generation
dataDir = fileparts(mfilename('fullpath'));

f_base = @(t) sin(t);        % <-- PLACEHOLDER: replace with your actual clean reference motion function
dt = 0.01;
T  = 10;                      % must cover MaxSteps*dt (1000*0.01 = 10) — matches env.MaxSteps
freq1_range = [4 6];          % <-- PLACEHOLDER: tremor frequency band 1 (Hz)
freq2_range = [8 12];         % <-- PLACEHOLDER: tremor frequency band 2 (Hz)
mag = 1;                      % <-- PLACEHOLDER: tremor magnitude scale

t_data = (0:dt:T)';
theta_base_vals = f_base(t_data);

theta_d = addTremor(f_base, dt, T, freq1_range, freq2_range, mag);  % tremor-corrupted angle trajectory

% Isolate just the involuntary tremor component (angle-domain)
theta_tremor = theta_d - theta_base_vals;

% Convert tremor angle into an equivalent torque disturbance,
% using the same dynamics structure as the environment: I*q_ddot + D*q_dot + K*q = tau
I_val = 0.05;   % <-- PLACEHOLDER: must match env.I
D_val = 0.1;    % <-- PLACEHOLDER: must match env.b
K_val = 1.0;    % <-- PLACEHOLDER: must match env.K

theta_tremor_dot  = gradient(theta_tremor, dt);
theta_tremor_ddot = gradient(theta_tremor_dot, dt);

tau_tremor_signal = I_val*theta_tremor_ddot + D_val*theta_tremor_dot + K_val*theta_tremor;

%% 2. Create and configure the environment
env = deepRLEnvironment();
env.ReferenceTrajectory = @(t) interp1(t_data, theta_base_vals, t);   % <-- CHANGED: clean trajectory, agent tracks this
env.TremorSignal = tau_tremor_signal;                                  % <-- CHANGED: torque disturbance, not angle data

%% 3. Validate the environment
validateEnvironment(env)

%% 4. Create the TD3 agent
agent = TD3AgentdeepRL(env);

%% Sanity Check
obs = reset(env);
action = getAction(agent, {obs});
disp(action)

%% 5. Train
% trainOpts = rlTrainingOptions(...)
% trainingStats = train(agent, env, trainOpts)