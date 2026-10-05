function arm1dof_sim(t1, q1, t2, q2, export)
    % arm1dof_sim Visualizes and compares two 1-DOF arm simulations.
    % Displays an overlay comparing voluntary movement against a tremor.
    %
    % arm1dof_sim(t1, q1, t2, q2, export) - if export is true, saves the
    % animation as 'arm1dof_sim.gif' in the current directory.
    if nargin < 5 || isempty(export)
        export = false;
    end
    L = 0.18;
    % Ensure row vectors
    t1 = t1(:)'; q1 = q1(:)';
    t2 = t2(:)'; q2 = q2(:)';
    % Interp timeline
    t_max = max(t1(end), t2(end));
    fps = 30;
    dt = 1 / fps;
    t_env = 0:dt:t_max;
    q1_interp = interp1(t1, q1, t_env, 'linear', 'extrap');
    q2_interp = interp1(t2, q2, t_env, 'linear', 'extrap');
    % Setup Figure and Axes (square, fixed size for consistent GIF export)
    fig = figure('Name', '1-DOF Arm Simulation Comparison', 'NumberTitle', 'off', ...
        'Color', 'w', 'Units', 'pixels', 'Position', [100 100 600 600]);
    ax = axes(fig);
    hold(ax, 'on');
    axis(ax, 'equal');
    % Viewport lock
    xlim(ax, [-0.2, 0.2]);
    ylim(ax, [-0.2, 0.2]);
    ax.XLimMode = 'manual';
    ax.YLimMode = 'manual';
    ax.Units = 'normalized';
    ax.Position = [0.12 0.12 0.80 0.78];  % consistent margin, leaves room for time text

    % Clean, modern axes styling
    ax.FontSize = 14;
    ax.LineWidth = 1.6;
    ax.TickDir = 'out';
    ax.GridColor = [0.75 0.75 0.75];
    ax.GridAlpha = 0.5;
    ax.MinorGridAlpha = 0.15;
    grid(ax, 'on');
    box(ax, 'on');

    xlabel(ax, 'X Position (m)', 'FontSize', 15);
    ylabel(ax, 'Y Position (m)', 'FontSize', 15);
    title(ax, 'Voluntary vs. Tremor Wrist Motion', 'FontSize', 18, 'FontWeight', 'bold');

    % Color palette (high-contrast, saturated for visibility at a distance)
    colVol  = [0.00 0.55 0.95];   % vivid blue - voluntary
    colTrem = [0.95 0.10 0.35];   % vivid magenta-red - tremor
    colBase = [0.10 0.10 0.10];   % near-black - base joint
    colDiffLo = [0.55 0.55 0.55]; % mid gray - small angular difference
    colDiffHi = [1.00 0.75 0.00]; % bright gold - large angular difference

    % Subtle guide circle showing the arm's reach envelope
    thetaCircle = linspace(0, 2*pi, 100);
    plot(ax, L*cos(thetaCircle), L*sin(thetaCircle), ':', ...
        'Color', [0.85 0.85 0.85], 'LineWidth', 1, 'HandleVisibility', 'off');

    % Trail buffers (fading history of joint positions)
    trailLen = 15;
    trail1x = nan(1, trailLen); trail1y = nan(1, trailLen);
    trail2x = nan(1, trailLen); trail2y = nan(1, trailLen);
    trail1 = scatter(ax, trail1x, trail1y, 18, colVol, 'filled', ...
        'MarkerFaceAlpha', 'flat', 'AlphaData', zeros(1,trailLen), ...
        'HandleVisibility', 'off');
    trail2 = scatter(ax, trail2x, trail2y, 18, colTrem, 'filled', ...
        'MarkerFaceAlpha', 'flat', 'AlphaData', zeros(1,trailLen), ...
        'HandleVisibility', 'off');

    % Initialize graphic handles
    % Base joint now has HandleVisibility turned off to keep it out of the legend
    plot(ax, 0, 0, 'o', 'MarkerSize', 13, 'MarkerFaceColor', colBase, ...
        'MarkerEdgeColor', 'none', 'HandleVisibility', 'off');

    % Angular-difference arc (small radius, near the base) 
    diffArc = plot(ax, nan, nan, '-', 'LineWidth', 4, ...
        'Color', colDiffLo, 'HandleVisibility', 'off');

    line1 = plot(ax, [0, 0], [0, 0], '-', 'LineWidth', 4, 'Color', colVol, ...
        'DisplayName', 'Voluntary');
    joint1 = plot(ax, 0, 0, 'o', 'MarkerSize', 16, 'MarkerFaceColor', colVol, ...
        'MarkerEdgeColor', 'w', 'LineWidth', 1.8, 'HandleVisibility', 'off');
    line2 = plot(ax, [0, 0], [0, 0], '-', 'LineWidth', 6, 'Color', colTrem, ...
        'DisplayName', 'Tremor');
    joint2 = plot(ax, 0, 0, 'o', 'MarkerSize', 16, 'MarkerFaceColor', colTrem, ...
        'MarkerEdgeColor', 'w', 'LineWidth', 1.8, 'HandleVisibility', 'off');

    % Connector line between the two fingertip positions 
    % Its color/thickness scale with the instantaneous angular difference,
    % making moments of large deviation visually pop.
    diffLine = plot(ax, [0, 0], [0, 0], '-', 'LineWidth', 3, ...
        'Color', colDiffLo, 'HandleVisibility', 'off');

    lgd = legend(ax, [line1, line2], 'Location', 'northeast');
    lgd.Box = 'on';
    lgd.FontSize = 14;
    lgd.EdgeColor = [0.85 0.85 0.85];

    % Time indicator text (top-left corner of the axes, in normalized units)
    timeText = text(ax, 0.03, 0.96, sprintf('t = %.1f s', 0), ...
        'Units', 'normalized', 'FontSize', 16, 'FontWeight', 'bold', ...
        'Color', [0.15 0.15 0.15], 'VerticalAlignment', 'top', ...
        'HorizontalAlignment', 'left', 'BackgroundColor', [1 1 1 0.7], ...
        'Margin', 3);

    % Numeric readout of the angular difference (deg), top-right 
    diffText = text(ax, 0.97, 0.96, sprintf('\\Delta\\theta = %.1f^\\circ', 0), ...
        'Units', 'normalized', 'FontSize', 16, 'FontWeight', 'bold', ...
        'Color', colDiffHi, 'VerticalAlignment', 'top', ...
        'HorizontalAlignment', 'right', 'BackgroundColor', [1 1 1 0.7], ...
        'Margin', 3);

    % Bring the voluntary (blue) arm to the very front, above everything
    % else drawn so far (including the tremor arm and diff connector).
    uistack(line1, 'top');
    uistack(joint1, 'top');

    % Reference scale used to saturate the difference color/linewidth.
    % Adjust maxDiffDeg if your tremor amplitudes are much larger/smaller.
    maxDiffDeg = 20;

    % GIF export setup
    gifFilename = 'graphs/arm1dof_sim.gif';
    % Animation Loop
    for frame = 1:length(t_env)
        tic;
        theta1 = q1_interp(frame);
        theta2 = q2_interp(frame);
        x1 = L * cos(theta1);
        y1 = L * sin(theta1);
        x2 = L * cos(theta2);
        y2 = L * sin(theta2);
        % Update data
        set(line1, 'XData', [0, x1], 'YData', [0, y1]);
        set(joint1, 'XData', x1, 'YData', y1);
        set(line2, 'XData', [0, x2], 'YData', [0, y2]);
        set(joint2, 'XData', x2, 'YData', y2);

        % Signed angular difference, wrapped to (-180, 180] deg 
        dtheta_deg = rad2deg(atan2(sin(theta2 - theta1), cos(theta2 - theta1)));
        magNorm = min(abs(dtheta_deg) / maxDiffDeg, 1);       % 0 (identical) -> 1 (large gap)
        diffColor = (1 - magNorm) * colDiffLo + magNorm * colDiffHi;

        % Small arc at the base sweeping from theta1 to theta2
        arcR = 0.045;
        arcTheta = linspace(theta1, theta1 + deg2rad(dtheta_deg), 20);
        set(diffArc, 'XData', arcR * cos(arcTheta), 'YData', arcR * sin(arcTheta), ...
            'Color', diffColor, 'LineWidth', 4 + 3 * magNorm);

        % Connector between fingertip positions, emphasized as the gap grows
        set(diffLine, 'XData', [x1, x2], 'YData', [y1, y2], ...
            'Color', diffColor, 'LineWidth', 3 + 3.5 * magNorm);

        % Update numeric difference readout
        set(diffText, 'String', sprintf('\\Delta\\theta = %.1f^\\circ', dtheta_deg), ...
            'Color', diffColor);

        % Shift trail buffers and append newest point, fading older ones
        trail1x = [trail1x(2:end), x1]; trail1y = [trail1y(2:end), y1];
        trail2x = [trail2x(2:end), x2]; trail2y = [trail2y(2:end), y2];
        fadeAlpha = linspace(0, 0.5, trailLen);
        set(trail1, 'XData', trail1x, 'YData', trail1y, 'AlphaData', fadeAlpha);
        set(trail2, 'XData', trail2x, 'YData', trail2y, 'AlphaData', fadeAlpha);
        % Update time indicator
        set(timeText, 'String', sprintf('t = %.1f s', t_env(frame)));
        % Reinforce viewport locking limits
        xlim(ax, [-0.2, 0.2]);
        ylim(ax, [-0.2, 0.2]);
        drawnow;
        if export
            % Capture current frame and write to GIF
            frameData = getframe(fig);
            im = frame2im(frameData);
            [imind, cm] = rgb2ind(im, 256);
            if frame == 1
                imwrite(imind, cm, gifFilename, 'gif', 'Loopcount', inf, 'DelayTime', dt);
            else
                imwrite(imind, cm, gifFilename, 'gif', 'WriteMode', 'append', 'DelayTime', dt);
            end
        end
        execution_time = toc;
        if ~export && dt > execution_time
            pause(dt - execution_time);
        end
    end
end