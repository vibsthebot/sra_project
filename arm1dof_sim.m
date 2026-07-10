function arm1dof_sim(t1, q1, t2, q2)
    % arm1dof_sim Visualizes and compares two 1-DOF arm simulations.
    % Displays an overlay comparing voluntary movement against a tremor.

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

    % Setup Figure and Axes
    fig = figure('Name', '1-DOF Arm Simulation Comparison', 'NumberTitle', 'off');
    ax = axes(fig); 
    
    hold(ax, 'on');
    grid(ax, 'on');
    axis(ax, 'equal');
    
    % Viewport lock
    xlim(ax, [-0.2, 0.2]);
    ylim(ax, [-0.2, 0.2]);
    ax.XLimMode = 'manual';
    ax.YLimMode = 'manual';

    xlabel(ax, 'X Position');
    ylabel(ax, 'Y Position');
    title(ax, '1-DOF Arm Simulation Comparison');

    % Initialize graphic handles
    % Base joint now has HandleVisibility turned off to keep it out of the legend
    plot(ax, 0, 0, 'ko', 'MarkerFaceColor', 'k', 'MarkerSize', 8, 'HandleVisibility', 'off');
    
    line1 = plot(ax, [0, 0], [0, 0], 'r-', 'LineWidth', 2.5, 'DisplayName', 'Voluntary');
    joint1 = plot(ax, 0, 0, 'ro', 'MarkerFaceColor', 'r', 'MarkerSize', 6, 'HandleVisibility', 'off');
    
    line2 = plot(ax, [0, 0], [0, 0], 'b--', 'LineWidth', 2, 'DisplayName', 'Tremor');
    joint2 = plot(ax, 0, 0, 'bo', 'MarkerFaceColor', 'b', 'MarkerSize', 6, 'HandleVisibility', 'off');

    legend(ax, 'Location', 'northeast');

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

        % Reinforce viewport locking limits
        xlim(ax, [-0.2, 0.2]);
        ylim(ax, [-0.2, 0.2]);

        drawnow;

        execution_time = toc;
        if dt > execution_time
            pause(dt - execution_time);
        end
    end
end