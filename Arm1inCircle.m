% SRA Track 12 - Robotics Revealed, Summer 2026
% 1-link arm version of Lab 2 — inverse kinematics to a fixed target

clear; clc; close all;

% ── System Parameters ───
L1 = 1.0;   % arm length (m)

J  = 0.5;   % rotational inertia of joint (kg*m^2)
b  = 0.1;   % viscous damping of joint    (N*m*s/rad)


%% ── Question 2 ──────────────────────────────────────────────────────────
%  Implement forward_kinematics_1link() in the FUNCTION DEFINITIONS section
%  at the bottom of this file. Then verify it here against your Q1 answers.
%  The function takes angles in RADIANS. Use deg2rad() when calling it with
%  degree values.

fprintf('=== Q2: FK Verification ===\n');

% Configuration 1
    [x_ee, y_ee] = forward_kinematics_1link(deg2rad(0), L1);
    fprintf('Config [0]   deg  ->  x = %.4f m,  y = %.4f m\n', x_ee, y_ee);

% Configuration 2
    [x_ee, y_ee] = forward_kinematics_1link(deg2rad(90), L1);
    fprintf('Config [90]  deg  ->  x = %.4f m,  y = %.4f m\n', x_ee, y_ee);

% Configuration 3
    [x_ee, y_ee] = forward_kinematics_1link(deg2rad(180), L1);
    fprintf('Config [180] deg  ->  x = %.4f m,  y = %.4f m\n', x_ee, y_ee);

% Configuration 4
    [x_ee, y_ee] = forward_kinematics_1link(deg2rad(270), L1);
    fprintf('Config [270] deg  ->  x = %.4f m,  y = %.4f m\n', x_ee, y_ee);


%% ── Question 3 ──────────────────────────────────────────────────────────
%  (disabled for now)

%{
fprintf('=== Q3: Animation ===\n');

t = linspace(0, 8, 800)';
th1_anim = 2*sin(t);
animate_1link(t, th1_anim, L1, 'Title', 'Q3: FK Verification Animation')
%}

%% ── Question 4 ──────────────────────────────────────────────────────────
%  Plot the robot workspace by evaluating FK over a grid of theta1 values.
%  For a single link, the reachable workspace is just the circle of
%  radius L1.

fprintf('=== Q4: Workspace Plot ===\n');

theta1 = deg2rad(-180:5:180);

x_points = zeros(size(theta1));
y_points = zeros(size(theta1));

for i = 1:length(theta1)
    [x_points(i), y_points(i)] = forward_kinematics_1link(theta1(i), L1);
end

figure;
scatter(x_points, y_points, 5, '.');
axis equal;
xlabel('x (m)');
ylabel('y (m)');
title('Workspace (1-link arm)');


%% ── Question 6 ──────────────────────────────────────────────────────────
%  Fill in the A, B, C, D matrices using your derivation from Question 5.
%  (kept here for reference / other parts of the lab — not used by the
%  inverse-kinematics section below, since IK is a kinematic-level
%  solution and doesn't need the dynamics model)

fprintf('=== Q6: State-Space Matrices ===\n');

% State vector: [theta1; omega1]  (2x1)
% Input vector: [tau1]            (1x1)
% Output vector: [theta1]         (1x1)

A = [0,     1;
     0,  -b/J];

B = [0;
     1/J];

C = [1, 0];

D = 0;

sys = ss(A, B, C, D);


%% ── Question 6 (inverse kinematics version) ────────────────────────────
%  Instead of a PID controller driving torque, we solve inverse
%  kinematics directly: given a desired end-effector point (x, y), find
%  the joint angle that reaches it. For a 1-link arm this is closed-form
%  — no iteration, no controller needed.
%
%  IK only gives a target ANGLE (not a trajectory), so a smooth
%  kinematic motion from the start angle to the IK solution is generated
%  using a minimum-jerk profile. This is pure kinematics: no torque, no
%  dynamics, no PID — the angle vs. time curve is just specified directly.
fprintf('=== Q6: Inverse Kinematics ===\n');

% Desired end-effector target point. Only points exactly on the circle
% of radius L1 are reachable by a 1-link arm — atan2 finds the angle
% that points toward this target regardless of its radius, but if
% target_x^2 + target_y^2 ~= L1^2 the arm will point at it without
% actually reaching it (the target marker won't sit exactly on the
% circle in that case).
target_x = -0.5;
target_y = 0.87;   % ~ L1*[cos(120deg), sin(120deg)] for L1 = 1

theta1_target = atan2(target_y, target_x);   % <-- the IK solution
fprintf('IK solution: theta1 = %.2f deg\n', rad2deg(theta1_target));

% Kinematic trajectory: minimum-jerk interpolation from start to target
% (smooth start/stop, no overshoot — this is a motion PLAN, not a
% simulated physical response)
theta1_start = 0;

dt     = 0.001;
t_move = 3;               % seconds to complete the motion
t      = (0:dt:5)';        % total sim time (holds at target after t_move)
N      = length(t);

tau_norm = min(t / t_move, 1);                       % 0 -> 1, clipped after t_move
s = 10*tau_norm.^3 - 15*tau_norm.^4 + 6*tau_norm.^5;   % minimum-jerk shape

theta1_log = theta1_start + (theta1_target - theta1_start) * s;
omega1_log = gradient(theta1_log, t);                  % velocity via numerical derivative

Y = theta1_log;
X = [theta1_log, omega1_log];
T = t;
theta1_target_log = theta1_target * ones(N,1);

% Plot joint angle and joint velocity
figure;

subplot(2,1,1)
plot(T, Y, 'LineWidth', 1.5); hold on
plot(T, theta1_target_log, 'k--', 'LineWidth', 1)
legend('\theta_1 actual', '\theta_1 target (IK solution)')
title('\theta_1')
ylabel('Angle (rad)')
grid on

subplot(2,1,2)
plot(T, X(:,2), 'LineWidth', 1.5)
title('\omega_1')
xlabel('Time (s)')
ylabel('Velocity (rad/s)')
grid on

% Animate, showing the target as a marker on the circle
animate_1link(t, Y, L1, 'Title', 'IK to Fixed Target', 'Speed', 2, ...
    'TargetAngle', theta1_target);

%% =========================================================================
%  FUNCTION DEFINITIONS
%  Put all your function implementations below here.
%  MATLAB requires functions to be at the end of a script file.
% ==========================================================================
function [x_ee, y_ee] = forward_kinematics_1link(theta1, L1)
    %{
    Computes the end-effector (x, y) position of a 1-link planar arm.
    Inputs:
        theta1 — joint angle in radians
        L1     — link length in meters
    Outputs:
        x_ee, y_ee — end-effector position in meters
    %}
    x_ee = L1*cos(theta1);
    y_ee = L1*sin(theta1);
end