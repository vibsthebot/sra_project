clc; clear; close all;

% =========================
% Parameters
% =========================
L1 = 1.0;

dt = 1/60;
T = 8;
t = (0:dt:T)';
N = length(t);

I = 1;     % inertia
b = 0.5;   % damping

% =========================
% Base trajectory (clean intent)
% =========================
theta_base = @(t) 0.8*sin(0.5*t) + 0.3*sin(2*t);

% =========================
% Tremor signal (from your addTremor)
% =========================
tremor_signal = addTremor(theta_base, dt, T, [4 6], [8 10], 0.1);

tremor_signal = tremor_signal(:);

% =========================
% CONTROL (optional but needed if you want tracking)
% =========================
Kp = 60;
Kd = 12;

theta = zeros(N,1);
theta_dot = zeros(N,1);

% =========================
% MAIN DYNAMICS LOOP (THIS is where torque happens)
% =========================
for k = 1:N-1

    tk = t(k);

    % desired clean trajectory (what you ACTUALLY want)
    theta_ref = theta_base(tk);

    theta_ref_next = theta_base(tk + dt);
    theta_ref_dot = (theta_ref_next - theta_ref)/dt;

    % error
    e = theta_ref - theta(k);
    e_dot = theta_ref_dot - theta_dot(k);

    % control torque
    tau_control = Kp*e + Kd*e_dot;

    % tremor torque (now treated as disturbance force)
    tau_tremor = tremor_signal(k);

    % dynamics
    theta_ddot = (tau_control + tau_tremor - b*theta_dot(k)) / I;

    theta_dot(k+1) = theta_dot(k) + theta_ddot*dt;
    theta(k+1) = theta(k) + theta_dot(k)*dt;

end

% =========================
% Animate RESULT (NOT theta_d anymore)
% =========================
PROJECTanimate_1DoF(t, theta, L1, ...
    'Speed', 1.0, ...
    'Trail', true, ...
    'Title', 'Torque-Based System with Tremor Disturbance');