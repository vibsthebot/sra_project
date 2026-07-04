dt = 1/40;
T = 3;

% base wrist torque function
f_base = @(t) t^2;   % example motion

f_tremor = addTremor(f_base, dt, T, [4 6], [8 10], 1);

t = 0:dt:T;
figure(1); clf;
plot(t, f_tremor);
hold on;
plot(t, f_base(t), '--r'); % Plot the base torque function for comparison
xlabel('Time (s)');
ylabel('Wrist Torque (Nm)');
title('Wrist Flex/Extension with Tremor');