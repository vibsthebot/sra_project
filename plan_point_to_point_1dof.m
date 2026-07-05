function [t, theta1] = plan_point_to_point_1dof(theta1_0, theta1_f, duration, fps)
% plan_point_to_point_1dof  Minimum-jerk joint trajectory for 1-DoF arm

if nargin < 4, fps = 60; end

N = round(duration * fps);
t = linspace(0, duration, N)';

tau = t / duration;
s = 10*tau.^3 - 15*tau.^4 + 6*tau.^5;   % minimum-jerk time scaling

% Take the shortest angular path (avoid unnecessary spinning past +-pi)
dtheta = wrapToPi(theta1_f - theta1_0);
theta1 = theta1_0 + dtheta * s;

end