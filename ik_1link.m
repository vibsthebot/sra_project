function theta1 = ik_1link(x, y, L1)
% ik_1link  Solve joint angle for a 1-link planar arm reaching (x,y)
%   Since a 1-DoF arm can only reach points on a circle of radius L1,
%   the target is first checked, then (if it's off the circle) projected
%   onto the nearest reachable point along the same direction.

r = sqrt(x^2 + y^2);

% adding tolerance & warning message because point may not be reachable

tol = 1e-6;
if abs(r - L1) > tol
    warning('ik_1link:unreachable', ...
        ['Target (%.3f, %.3f) is at distance %.3f from origin, but the arm ' ...
        'length is %.3f. Only the direction to the target is achievable; ' ...
        'the arm will point at it but the exact point may not be reached.'], ...
        x, y, r, L1);
end

theta1 = atan2(y, x); 
% inverse kinematics - atan2 function gives the angle between x-axis and 
% given (x,y) point so since only 1 DoF, the arm can automatically go there

end