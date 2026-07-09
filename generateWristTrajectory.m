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
    if nargin < 2 || isempty(nWaypoints)
        nWaypoints = 10;
    end
    if nargin < 3 || isempty(thetaMin)
        thetaMin = -pi/4;
    end
    if nargin < 4 || isempty(thetaMax)
        thetaMax = pi/4;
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
end