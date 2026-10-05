function theta = generateWristTrajectory(t, epSeed, nWaypoints, thetaMin, thetaMax)
    % GENERATEWRISTTRAJECTORY Generates a smooth random wrist position trajectory.
    %
    % INPUTS:
    %   t          - Time vector (e.g., 0:1/40:10)
    %   epSeed     - (Optional) Random seed for reproducibility
    %   nWaypoints - (Optional) Number of random waypoints (default: 10)
    %   thetaMin   - (Optional) Minimum angle in radians (default: -pi/2)
    %   thetaMax   - (Optional) Maximum angle in radians (default: pi/2)
    %
    % OUTPUT:
    %   theta      - Vector same length/orientation as t containing trajectory

    % Handle 't' input and plotting flag
    if nargin < 1 || isempty(t)
        t = 0:1/40:10;
        toplot = true;
        rng(9);
    else
        toplot = false;
    end

    % Handle optional arguments safely
    if nargin < 2 || isempty(epSeed)
        epSeed = [];
    end
    if nargin < 3 || isempty(nWaypoints)
        nWaypoints = 10;
    end
    if nargin < 4 || isempty(thetaMin)
        thetaMin = -pi/2;
    end
    if nargin < 5 || isempty(thetaMax)
        thetaMax = pi/2;
    end

    % Set random seed if provided
    if ~isempty(epSeed)
        rng(epSeed);
    end

    % Remember original shape of t to match output shape
    isColumn = iscolumn(t);
    tRow = t(:)';

    % Generate random waypoints in time and angle
    tWaypoints = linspace(tRow(1), tRow(end), nWaypoints);
    thetaWaypoints = thetaMin + (thetaMax - thetaMin) * rand(1, nWaypoints);
    thetaWaypoints(1) = 0; % Start trajectory at zero position

    % Interpolate smoothly through waypoints (shape-preserving)
    theta = interp1(tWaypoints, thetaWaypoints, tRow, 'pchip');

    % Clip in case of any overshoot
    theta = min(max(theta, thetaMin), thetaMax);

    % Match original orientation of t
    if isColumn
        theta = theta';
    end

    % Plotting block
    if toplot
        figure(1); clf;
        set(gcf, 'Units', 'pixels', 'Position', [100 100 800 450], 'Color', 'w');

        plot(tRow, theta, 'LineWidth', 2.5, 'Color', [0 0.4470 0.7410]);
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
        ax.Position = [0.12 0.15 0.80 0.75];

        xlabel('Time (s)', 'FontSize', 16);
        ylabel('Wrist Angle (rad)', 'FontSize', 16);
        title('Simulated Wrist Trajectory', 'FontSize', 18, 'FontWeight', 'normal');

        xlim([tRow(1) tRow(end)]);
        ylim([thetaMin thetaMax] * 1.05);

        if ~exist('graphs', 'dir')
            mkdir('graphs');
        end
        exportgraphics(gcf, 'graphs/wristTrajectory.png', 'Resolution', 300, 'Padding', 'figure');
    end
end