%% evaluateDeepRL.m

obs = reset(env);
output_signal = zeros(env.MaxSteps, 1); % empty vector to store wrist angle at every timestep

for k = 1:env.MaxSteps % filling in output signal vector
    action = getAction(agent, {obs}); % action is set to a cell-wrapped numeric torque value
    [obs, reward, isDone] = step(env, action{1}); % step function evaluates trajectory & voluntary + tremor torques to build observation, compute reward, and check if episode should end (max steps reached?)
    output_signal(k) = env.theta; % env.theta gets current wrist angle - is stored in output signal vector
end

t_eval = (0:env.dt:(env.MaxSteps-1)*env.dt)'; % creates a time vector with timestep size dt
voluntary_signal = env.ReferenceTrajectory(t_eval); % creates vector of voluntary angles - same size as time vector
input_tremor_signal = arrayfun(env.TremorSignal, t_eval); % creates vector of tremor torques - same size as time vector

residual_signal = output_signal - voluntary_signal; % output - voluntary = residual (remaining tremors that were not cancelled out)
R = 1 - rms(residual_signal) / rms(input_tremor_signal); % rms converts vectors into single number for calculations
R_pct = R * 100; % converts R to a percentage

fprintf('Tremor reduction: %.2f%%\n', R_pct);

figure; % plotting voluntary signal (red) vs output signal (blue) 
plot(t_eval, voluntary_signal, 'r', 'LineWidth', 1.5); hold on
plot(t_eval, output_signal, 'b');
legend('Voluntary (reference)', 'Output (trained agent)')
xlabel('Time (s)');
ylabel('\theta (rad)')
title(sprintf('Trained Agent Tracking - %.2f%% tremor reduction', R_pct))