% System Parameters
J = 0.0025;   % kg·m² (wrist inertia)
b = 0.03;     % N·m·s/rad (viscous damping)
k = 0.15;     % N·m/rad (ADD STIFFNESS - adjust this value to control return force)

A = [0 1; -k/J -b/J]; % Note the new -k/J term here
B = [0; 1/J];
C = [1 0];
D = zeros(1);

% Simulation Time
T = 15;
t = (0:0.01:T); % 100 Hz sampling rate

% Torques
f_oscillation = 1.0; 
max_torque = 0.5;

t_voluntary = generate_regular_oscillation(t, f_oscillation, max_torque);
t_tremor = generateWristTremor(t, 1.0); % Call the 1-DoF function
tau = t_voluntary + t_tremor;

tau_voluntary.time = t;
tau_voluntary.signals.values = t_voluntary(:);
tau_voluntary.signals.dimensions = 1;
tau_tremor.time = t;
tau_tremor.signals.values = t_tremor(:);
tau_tremor.signals.dimensions = 1;

tau_in.time = t;
tau_in.signals.values = tau(:);
tau_in.signals.dimensions = 1;

% Simulate State-Space Systems
sys = ss(A, B, C, D);
[Y, ~, X] = lsim(sys, tau, t);

sys_voluntary = ss(A, B, C, D);
[Y_voluntary, ~, ~] = lsim(sys_voluntary, t_voluntary, t);

%% --- Plotting ---
figure(1); clf;
plot(t, Y(:,1), 'b', 'LineWidth', 1.5); hold on;
plot(t, Y_voluntary(:,1), 'r--', 'LineWidth', 1.2);
title("Joint Position");
xlabel("Time (s)");
ylabel("Angle (rad)");
legend("Total Response (with Tremor)", "Voluntary Only");
grid on;

figure(2); clf;
plot(t, X(:,2), 'm', 'LineWidth', 1.5);
title("Joint Velocity");
xlabel("Time (s)");
ylabel("Angle (rad/s)");
legend("Velocity");
grid on;

figure(3); clf;
plot(t, tau, 'g', 'LineWidth', 1.2);
hold on;
plot(t, t_voluntary, 'r', 'LineWidth',1.2);
hold off;
title("Total Input Torque (Voluntary + Tremor)");
legend("Tremor", "Voluntary")
xlabel("Time (s)");
ylabel("Torque (Nm)");
grid on;

PROJECTanimate_1DoF(t, Y(:,1), 1);
PROJECTanimate_1DoF(t, Y_voluntary(:,1), 1);

function torque_seq = generate_regular_oscillation(t, f, tau_max)
% Inputs:
% t       - Time vector from your main script (e.g., 0:0.01:15)
% f       - Frequency of oscillation in Hz (e.g., 1.0 Hz)
% tau_max - Maximum torque amplitude in Nm (e.g., 0.5 Nm)

% Gravity/bias torque (optional, set to 0 if horizontal)
tau_bias = 0.0; 

% Calculate the clean sinusoidal torque
torque_seq = tau_max * sin(2 * pi * f * t) + tau_bias;
end