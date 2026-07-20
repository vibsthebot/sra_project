function theta = generateWristTrajectory(t, nWaypoints, thetaMin, thetaMax)
    % INPUT
    % t - time vector (e.g., 0:1/100:5)
    % nWaypoints - (optional) number of random waypoints, default 6
    % thetaMin - (optional) minimum angle, default 0 (radians)
    % thetaMax - (optional) maximum angle, default pi/2 (radians)
    %
    % OUTPUT
    % theta - vector same size as t, containing the trajectory
    % Handle default arguments
        toplot = false;
    if nargin < 1 || isempty(t)
            rng(1);
            t = 0:1/40:10;
            toplot = true;
    end
    rng(1);
    if nargin < 2 || isempty(nWaypoints)
            nWaypoints = 10;
    end
    if nargin < 3 || isempty(thetaMin)
            thetaMin = -pi/2;
    end
    if nargin < 4 || isempty(thetaMax)
            thetaMax = pi/2;
    end
    % Ensure t is a row vector for consistency
    t = t(:)';
    % Random waypoints in time and angle
    tWaypoints = linspace(t(1), t(end), nWaypoints);
    thetaWaypoints = thetaMin + (thetaMax - thetaMin) * rand(1, nWaypoints);
    thetaWaypoints(1) = 0;
    % Interpolate smoothly through waypoints (shape-preserving)
    theta = interp1(tWaypoints, thetaWaypoints, t, 'pchip');
    % Clip in case of any overshoot
    theta = min(max(theta, thetaMin), thetaMax);
    if toplot == true
        figure(1); clf;
        set(gcf, 'Units', 'pixels', 'Position', [100 100 800 450], 'Color', 'w');
 
        plot(t, theta, 'LineWidth', 2.5, 'Color', [0 0.4470 0.7410]);
        hold on;
        plot(tWaypoints, thetaWaypoints, 'o', ...
             'MarkerSize', 7, 'MarkerFaceColor', [0.85 0.33 0.10], ...
             'MarkerEdgeColor', 'none');
        hold off;
    
        grid on;
        box off;
        ax = gca;
        ax.FontSize = 14;
        ax.LineWidth = 1.2;
        ax.TickDir = 'out';
        ax.Units = 'normalized';
        ax.Position = [0.12 0.15 0.80 0.75];  % consistent margin on all sides
    
        xlabel('Time (s)', 'FontSize', 16);
        ylabel('Wrist Angle (rad)', 'FontSize', 16);
        title('Simulated Wrist Trajectory', 'FontSize', 18, 'FontWeight', 'normal');
    
        xlim([t(1) t(end)]);
        ylim([thetaMin thetaMax] * 1.05);
    
        exportgraphics(gcf, 'wristTrajectory.png', 'Resolution', 300, 'Padding', 'figure');
    end
end