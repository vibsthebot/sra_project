function animate_1link(t, theta1, L1, varargin)
% Chris Cheney
% crcheney@ucsb.edu
% SRA Track 12 - Robotics Revealed, Summer 2026
% Lab 2: Introduction to Kinematics and State Space Dynamics
%
% ANIMATE_1LINK  Animate a 1-link planar arm from simulation data.
%
% Usage:
%   animate_1link(t, theta1, L1)
%   animate_1link(t, theta1, L1, 'Speed', 2)
%   animate_1link(t, theta1, L1, 'Trail', true)
%
% Inputs:
%   t       - time vector (N x 1), seconds
%   theta1  - joint angle history (N x 1), radians
%   L1      - link length (scalar), meters
%
% Optional name-value pairs:
%   'Speed'   - playback speed multiplier (default 1.0)
%   'Trail'   - show end-effector trail (default true)
%   'Title'   - figure title string (default '1-Link Arm Animation')
%
% Close the figure to stop early.

% ── Parse optional arguments ─────────────────────────────────────────────
p = inputParser;
addParameter(p, 'Speed', 1.0,              @(x) isnumeric(x) && x > 0);
addParameter(p, 'Trail', true,             @islogical);
addParameter(p, 'Title', '1-Link Arm Animation', @ischar);
addParameter(p, 'TargetAngle', [],         @(x) isempty(x) || isnumeric(x));
parse(p, varargin{:});

speed        = p.Results.Speed;
showTrail    = p.Results.Trail;
figTitle     = p.Results.Title;
targetAngle  = p.Results.TargetAngle;

% ── Validate inputs ───────────────────────────────────────────────────────
t      = t(:);
theta1 = theta1(:);
N = length(t);
assert(length(theta1) == N, 'animate_1link: t and theta1 must be the same length.');

% ── Pre-compute joint positions ───────────────────────────────────────────
x0 = zeros(N,1);  y0 = zeros(N,1);   % base, always at origin
x1 = L1 * cos(theta1);
y1 = L1 * sin(theta1);

% ── Axis limits with 15% padding ─────────────────────────────────────────
ax_lim = L1 * 1.15;

% ── Set up figure ─────────────────────────────────────────────────────────
fig = figure('Name', figTitle, 'Color', 'w', 'NumberTitle', 'off');
ax  = axes('Parent', fig);
hold(ax, 'on');
axis(ax, 'equal');
axis(ax, [-ax_lim ax_lim -ax_lim ax_lim]);
grid(ax, 'on');
ax.GridAlpha = 0.2;
xlabel(ax, 'x (m)', 'FontSize', 12);
ylabel(ax, 'y (m)', 'FontSize', 12);
title(ax, figTitle, 'FontSize', 13, 'FontWeight', 'bold');

% ── Graphic handles ───────────────────────────────────────────────────────
hLink1 = plot(ax, [0 0], [0 0], '-', 'Color', [0.15 0.40 0.75], 'LineWidth', 5);

jointOpts = {'o', 'MarkerSize', 12, 'LineWidth', 2};
hJ0 = plot(ax, 0, 0, jointOpts{:}, 'Color', 'k', 'MarkerFaceColor', [0.3 0.3 0.3]);
hJ1 = plot(ax, 0, 0, jointOpts{:}, 'Color', [0.15 0.40 0.75], 'MarkerFaceColor', 'w');

if showTrail
    hTrail  = plot(ax, NaN, NaN, '-', 'Color', [0.15 0.40 0.75 0.5], 'LineWidth', 1.2);
    trail_x = NaN(N,1);
    trail_y = NaN(N,1);
end

hTime = text(ax, -ax_lim*0.95, ax_lim*0.90, '', 'FontSize', 11, ...
    'FontName', 'Courier', 'Color', [0.2 0.2 0.2]);

% Target marker (fixed point on the circle, if provided)
if ~isempty(targetAngle)
    xT = L1*cos(targetAngle);
    yT = L1*sin(targetAngle);
    plot(ax, xT, yT, 'p', 'MarkerSize', 16, 'Color', [0.85 0.35 0.15], ...
        'MarkerFaceColor', [0.95 0.6 0.2], 'LineWidth', 1.5);
end

% ── Animation loop ────────────────────────────────────────────────────────
tic;
sim_start = t(1);

for k = 1:N
    if ~ishandle(fig)
        break;
    end

    set(hLink1, 'XData', [x0(k), x1(k)], 'YData', [y0(k), y1(k)]);
    set(hJ1, 'XData', x1(k), 'YData', y1(k));

    if showTrail
        trail_x(k) = x1(k);
        trail_y(k) = y1(k);
        set(hTrail, 'XData', trail_x(1:k), 'YData', trail_y(1:k));
    end

    set(hTime, 'String', sprintf('t = %.2f s', t(k)));

    drawnow limitrate;

    elapsed_wall = toc;
    elapsed_sim  = (t(k) - sim_start) / speed;
    pause_time   = elapsed_sim - elapsed_wall;
    if pause_time > 0.001
        pause(pause_time);
    end
end

if ishandle(fig)
    title(ax, [figTitle, '  —  complete'], 'FontSize', 13, 'FontWeight', 'bold');
end

end