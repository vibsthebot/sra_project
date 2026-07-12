%{

figure;
subplot(3,1,1)
plot(t_data, theta_base_vals)
title('Clean reference trajectory (theta\_ref)')

subplot(3,1,2)
plot(t_data, tau_tremor_signal)   % or however you're evaluating it over t_data
title('Tremor torque signal (tau\_t)')

subplot(3,1,3)
plot(t_data, theta_base_vals)
hold on
% compare against what happens if you run the plant with NO control torque at all
title('Sanity check: does reference + tremor look physically reasonable?')

%}

env.reset();
for k = 1:env.MaxSteps
    [obs, reward, isDone] = env.step(0);   % force zero control torque
    theta_history(k) = env.theta;
end

figure;
plot(t_data(1:env.MaxSteps), theta_base_vals(1:env.MaxSteps), 'b'); hold on
plot(t_data(1:env.MaxSteps), theta_history, 'r');
legend('Reference (clean)', 'Actual (no control, tremor only)')
title('Does raw tremor look physically reasonable?')