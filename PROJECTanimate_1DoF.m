function PROJECTanimate_1DoF(t, theta1, L1, varargin)
% ── Parse optional arguments ─────────────────────────────────────────────
p = inputParser;
addParameter(p, 'Speed', 1.0,              @(x) isnumeric(x) && x > 0);
addParameter(p, 'Trail', true,             @islogical);
addParameter(p, 'Title', '2-Link Robot Arm Animation', @ischar);
parse(p, varargin{:});

speed      = p.Results.Speed;
showTrail  = p.Results.Trail;
figTitle   = p.Results.Title;

% ── Validate inputs ───────────────────────────────────────────────────────
t      = t(:);
theta1 = theta1(:);
N = length(t);

assert(length(theta1) == N);

% ── Pre-compute joint positions ───────────────────────────────────────────
% Joint 0: base (always at origin)
% Joint 1: end of link 1
% Joint 2: end of link 2/end-effector

x0 = zeros(N,1);  y0 = zeros(N,1);

x1 = L1 .* cos(theta1);
y1 = L1 * sin(theta1);

% ── Axis limits with 10% padding ─────────────────────────────────────────
reach = L1;
ax_lim = reach * 1.15;

% ── Set up figure ─────────────────────────────────────────────────────────
fig = figure('Name', figTitle, 'Color', 'w', 'NumberTitle', 'off');
ax  = axes('Parent', fig);
hold(ax, 'on');
axis(ax, 'equal');
axis(ax, [-ax_lim ax_lim -ax_lim ax_lim]);
grid(ax, 'on');
ax.GridAlpha = 0.2;

% Force all axes text/lines to black
ax.XColor = 'k';
ax.YColor = 'k';

xlabel(ax, 'x (m)', 'FontSize', 12);
ylabel(ax, 'y (m)', 'FontSize', 12);
title(ax, figTitle, 'FontSize', 13, 'FontWeight', 'bold', 'Color', 'k');

% Draw workspace boundary (dashed circle at max reach)
ang = linspace(0, 2*pi, 360);
% plot(ax, reach*cos(ang), reach*sin(ang), '--', 'Color', [0.8 0.8 0.8], 'LineWidth', 1);

% ── Graphic handles ───────────────────────────────────────────────────────
% Links
hLink1 = plot(ax, [0 0], [0 0], '-',  'Color', [0.15 0.40 0.75], 'LineWidth', 5);

% Joints (circles)
jointOpts = {'o', 'MarkerSize', 12, 'LineWidth', 2};
hJ0 = plot(ax, 0, 0, jointOpts{:}, 'Color', 'k',                'MarkerFaceColor', [0.3 0.3 0.3]);
hJ1 = plot(ax, 0, 0, jointOpts{:}, 'Color', [0.15 0.40 0.75],  'MarkerFaceColor', 'w');

% End-effector trail
if showTrail
    hTrail_link1  = plot(ax, NaN, NaN, '-', 'Color', [0.15 0.40 0.75 0.75], 'LineWidth', 1.2);
    trail_x_link1 = NaN(N,1);
    trail_y_link1 = NaN(N,1);
end

% Time label
hTime = text(ax, -ax_lim*0.95, ax_lim*0.90, '', 'FontSize', 11, ...
    'FontName', 'Courier', 'Color', [0.2 0.2 0.2]);

% Legend
legend(ax, [hLink1, hLink2], {'Link 1', 'Link 2'}, ...
    'Location', 'northeast', 'FontSize', 10);

% ── Animation loop ────────────────────────────────────────────────────────
dt_sim  = mean(diff(t));          % simulation timestep
dt_wall = dt_sim / speed;         % real wall-clock time per frame

tic;
sim_start = t(1);

for k = 1:N
    % Check if figure was closed
    if ~ishandle(fig)
        break;
    end

    % Update links
    set(hLink1, 'XData', [x0(k), x1(k)], 'YData', [y0(k), y1(k)]);

    % Update joints
    set(hJ1, 'XData', x1(k), 'YData', y1(k));

    % Update trail
    if showTrail
        trail_x_link1(k) = x1(k);
        trail_y_link1(k) = y1(k);
        set(hTrail_link1, 'XData', trail_x_link1(1:k), 'YData', trail_y_link1(1:k));
    end

    % Update time label
    set(hTime, 'String', sprintf('t = %.2f s', t(k)));

    drawnow limitrate;

    % Pace to real time
    elapsed_wall = toc;
    elapsed_sim  = (t(k) - sim_start) / speed;
    pause_time   = elapsed_sim - elapsed_wall;
    if pause_time > 0.001
        pause(pause_time);
    end
end

% Final frame hold
if ishandle(fig)
    title(ax, [figTitle, '  —  complete'], 'FontSize', 13, 'FontWeight', 'bold');
end

end