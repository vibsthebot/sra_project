%{

% Physical Arm Parameters
L1 = 1;

J = 1;
b = 0.5;

% Defining time vector and theta 1
t = linspace(0, 8, 800)';
th1_anim = 2*sin(t);

% Calling animate function
PROJECTanimate_1DoF(t, th1_anim, L1, 'Title', '1 DoF Animation');

%}

L1 = 1.0;

theta1_0 = 0;              % current/starting angle

x_target = 0.7;
y_target = -0.7;         

theta1_f = ik_1link(x_target, y_target, L1);

[t, theta1] = plan_point_to_point_1dof(theta1_0, theta1_f, 2.0);

PROJECTanimate_1DoF(t, theta1, L1, 'Speed', 1.0, 'Trail', true, ...
    'Title', sprintf('Reaching (%.2f, %.2f)', x_target, y_target));


