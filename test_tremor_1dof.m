clc; clear; close all;

% =========================
% Physical Arm Parameters
% =========================
L1 = 1.0;

% =========================
% Define desired function
% =========================
theta_d = @(t) 0.5 * sin(2 * pi * 0.5 * t);
% =========================
% Time Setup (Synchronized)
% =========================
dt = 1/40;          % Timestep (40 Hz)
T = 8;              % Total duration (changed to 8s to match original intent)
t = (0:dt:T)';      % Column vector for time

% =========================
% Sample the function with Tremor
% =========================
% Fixed: Passed 'theta_d' instead of 'f_base'
theta_tremor = addTremor(theta_d, dt, T, [4 6], [8 10], 0.05);

% Ensure it's a column vector for the animation function
theta_tremor = theta_tremor(:); 

figure('Name', 'Trajectory Comparison', 'Color', 'w');
plot(t, theta_d(t), 'k--', 'LineWidth', 2); % Clean reference signal
hold on;
plot(t, theta_tremor, 'r', 'LineWidth', 1);  % Noisy tremor signal
hold off;

grid on;
xlabel('Time (seconds)');
ylabel('Angle \theta (rad)');
title('Desired Trajectory vs. Simulated Tremor');
legend('Desired (\theta_d)', 'With Tremor (\theta_{tremor})', 'Location', 'best');
% =========================
% Animate
% =========================
% Fixed: Changed 'theta1' to 'theta_tremor' to actually show the tremor
PROJECTanimate_1DoF(t, theta_tremor, L1, ...
    'Speed', 1.0, ...
    'Trail', true, ...
    'Title', '1-DoF Function Tracking (With Tremor)');

