%% pretrainImitation.m
%
% Behavioral-cloning pretraining for the wrist-tremor TD3 actor.
%
% IDEA
% ----
% We can't directly train the RL actor to output tau_control = -tau_t(t),
% because tau_t(t) isn't part of the agent's observation (that's the
% "unobservable disturbance" issue discussed earlier -- rewarding the RL
% agent for matching -tau_t(t) directly makes it try to guess a signal it
% can't see). But we CAN use -tau_t(t) as an "expert" demonstration signal
% to build a supervised (observation -> action) dataset OFFLINE, where we
% have privileged access to tau_t(t) at data-generation time. We then train
% a small network to imitate this expert mapping using only the actor's
% real observation vector [theta, theta_dot, theta_ref, theta_ref_dot].
%
% The resulting network won't be perfect (same partial-observability limit
% applies -- a single instantaneous observation can't always disambiguate
% tremor phase), but it gives the actor a MUCH better starting point than
% random weights: roughly "apply torque proportional to your current
% tracking error and rate," which approximates competent damping behavior
% before RL fine-tuning ever begins. This should reduce the amount of
% early-training random exploration needed to reach non-destructive
% behavior (fewer of the isOutOfBounds crashes seen during cold-start RL).
%
% WORKFLOW
% --------
% 1. Generate N episodes of expert (observation, action) pairs by running
%    the environment's plant dynamics with tau_control = -tau_t(t) applied
%    at each step (using the SAME RK4 integration as the real environment,
%    so the resulting theta/theta_dot trajectory is self-consistent).
% 2. Vary tremor magnitude/trajectory across episodes for generalization
%    (matches "Stage 2/3" of the curriculum discussed earlier -- feel free
%    to restrict this to fixed-trajectory-only if you're doing Stage 1).
% 3. Train a feedforward network via supervised regression (MSE loss) to
%    map observation -> action.
% 4. Extract the trained weights and load them into the TD3 agent's actor
%    network before RL training begins.
%
% This script is standalone -- it does NOT require an rlTD3Agent object to
% exist yet. Run this first, save the resulting network, then load it into
% your agent's actor in TD3AgentdeepRL.m (see loadPretrainedActor.m,
% written separately, for that step).

clear; clc;

%% ---- Config ----
numEpisodes      = 300;      % number of expert episodes to generate
dt                = 1/40;
trajLength        = 10;       % seconds
tauMax            = 0.3;      % must match actInfo.UpperLimit in TD3AgentdeepRL
tremorMagRange    = [0.3 1.0];% vary tremor magnitude across episodes for generalization

% Physical plant parameters -- MUST match deepRLEnvironment's defaults
p.m  = 0.43; p.l = 0.18; p.g = 9.8; p.J = 0.01;
p.k0 = -0.4; p.k1 = -0.2; p.k2 = 0.5; p.k3 = -1.3;

%% ---- Generate expert demonstrations ----
fprintf('Generating %d expert episodes...\n', numEpisodes);

allObs    = [];   % will be [4 x N] : theta, theta_dot, theta_ref, theta_ref_dot
allAction = [];   % will be [1 x N] : expert tau_control = clip(-tau_t(t), -tauMax, tauMax)

t = (0:dt:trajLength)';
nSteps = length(t);

for ep = 1:numEpisodes
    % Randomize tremor magnitude per episode for generalization.
    % (For Stage-1-only pretraining, fix this to a single value instead.)
    tremorMag = tremorMagRange(1) + diff(tremorMagRange)*rand();

    theta_ref = generateWristTrajectory(t);
    [tau_v, ~, ~] = positionToTorque(t, theta_ref, p);
    tau_t = generateWristTremor(t, tremorMag);

    ReferenceTrajectory = @(x) interp1(t, theta_ref, x, 'pchip', 'extrap');
    VoluntaryTorque     = @(x) interp1(t, tau_v,     x, 'pchip', 'extrap');
    TremorSignal        = @(x) interp1(t, tau_t,     x, 'pchip', 'extrap');

    % Roll out the plant with expert control tau_control = -tau_t(t_now),
    % using the SAME RK4 scheme as the real environment so state evolution
    % matches what the RL env would actually produce.
    theta = 0; theta_dot = 0;

    epObs    = zeros(4, nSteps-1);
    epAction = zeros(1, nSteps-1);

    for i = 1:nSteps-1
        t_now  = t(i);
        t_next = t(i+1);

        theta_ref_now  = ReferenceTrajectory(t_now);
        theta_ref_next = ReferenceTrajectory(t_next);
        theta_ref_dot  = (theta_ref_next - theta_ref_now) / dt;

        % Expert action: best-effort instantaneous tremor cancellation,
        % clipped to the actuator's real torque range.
        tau_expert = max(min(-TremorSignal(t_now), tauMax), -tauMax);

        % Record (observation, expert action) BEFORE integrating --
        % this matches what the RL agent would see at decision time.
        epObs(:,i)  = [theta; theta_dot; theta_ref_now; theta_ref_dot];
        epAction(i) = tau_expert;

        % RK4 integrate one step forward using the expert torque
        x = [theta; theta_dot];
        h = dt;
        k1 = wristDynamicsLocal(t_now,       x,             tau_expert, VoluntaryTorque, TremorSignal, p);
        k2 = wristDynamicsLocal(t_now + h/2, x + (h/2)*k1,  tau_expert, VoluntaryTorque, TremorSignal, p);
        k3 = wristDynamicsLocal(t_now + h/2, x + (h/2)*k2,  tau_expert, VoluntaryTorque, TremorSignal, p);
        k4 = wristDynamicsLocal(t_now + h,   x + h*k3,      tau_expert, VoluntaryTorque, TremorSignal, p);
        x_next = x + (h/6)*(k1 + 2*k2 + 2*k3 + k4);

        theta     = x_next(1);
        theta_dot = x_next(2);
    end

    allObs    = [allObs,    epObs];    %#ok<AGROW>
    allAction = [allAction, epAction]; %#ok<AGROW>

    if mod(ep, 50) == 0
        fprintf('  ...%d/%d episodes generated\n', ep, numEpisodes);
    end
end

fprintf('Total demonstration samples: %d\n', size(allObs,2));

%% ---- Normalize observations (match TD3's rescale-zero-one bounds) ----
% Must match ObservationInfo.LowerLimit/UpperLimit in TD3AgentdeepRL.m
obsLow  = [-pi/2; -14; -pi/2; -14];
obsHigh = [ pi/2;  14;  pi/2;  14];

obsNorm = (allObs - obsLow) ./ (obsHigh - obsLow);   % now in [0,1], matches agent's rescale-zero-one normalization

%% ---- Build a small feedforward network for behavioral cloning ----
% Architecture kept simple and roughly matches a plausible TD3 actor body
% (adjust NumHiddenUnit here to match agtInitOpts.NumHiddenUnit if you
% want closer weight-compatibility, though exact layer-for-layer transfer
% into rlTD3Agent's internal actor requires matching layer names/sizes --
% see loadPretrainedActor.m for how this network's weights get mapped in).
layers = [
    featureInputLayer(4, 'Name', 'obs')
    fullyConnectedLayer(256, 'Name', 'fc1')
    reluLayer('Name', 'relu1')
    fullyConnectedLayer(256, 'Name', 'fc2')
    reluLayer('Name', 'relu2')
    fullyConnectedLayer(1, 'Name', 'fc_out')
    tanhLayer('Name', 'tanh_out')            % output in [-1,1]
];

net = dlnetwork(layerGraph(layers));

%% ---- Supervised training loop (behavioral cloning, MSE loss) ----
XTrain = dlarray(obsNorm, 'CB');                 % [4 x N], channel-batch format
YTrain = dlarray(allAction / tauMax, 'CB');       % scale target to [-1,1] to match tanh output

numEpochsBC   = 30;
miniBatchSize = 256;
learnRate     = 1e-3;

numObs = size(XTrain, 2);
numBatches = floor(numObs / miniBatchSize);

avgGrad = []; avgSqGrad = [];
iteration = 0;

fprintf('Starting behavioral cloning training...\n');
for epoch = 1:numEpochsBC
    idxShuffle = randperm(numObs);
    epochLoss = 0;

    for b = 1:numBatches
        idx = idxShuffle((b-1)*miniBatchSize+1 : b*miniBatchSize);
        Xb = XTrain(:, idx);
        Yb = YTrain(:, idx);

        [loss, gradients] = dlfeval(@modelLoss, net, Xb, Yb);

        iteration = iteration + 1;
        [net, avgGrad, avgSqGrad] = adamupdate(net, gradients, avgGrad, avgSqGrad, iteration, learnRate);

        epochLoss = epochLoss + double(loss);
    end

    fprintf('Epoch %d/%d  avg MSE loss: %.6f\n', epoch, numEpochsBC, epochLoss/numBatches);
end

%% ---- Save the pretrained network and normalization bounds ----
save('pretrainedActorBC.mat', 'net', 'obsLow', 'obsHigh', 'tauMax');
fprintf('Saved pretrained network to pretrainedActorBC.mat\n');

%% ---- Evaluate + plot: BC network output vs expert torque, one 10s episode ----
% Roll out a fresh test episode (new random tremor magnitude, not
% necessarily seen during training) using the plant dynamics, but this
% time query the TRAINED NETWORK for tau_control at each step (rather than
% the expert -tau_t(t) used to generate training data). This shows how
% well the network learned to imitate the expert from observations alone
% -- since tau_t(t) is NOT part of the observation, expect the network's
% output to correlate with but not perfectly match the expert curve.

fprintf('Running held-out test episode for plotting...\n');

testTremorMag = tremorMagRange(1) + diff(tremorMagRange)*rand();

theta_ref_test = generateWristTrajectory(t);
[tau_v_test, ~, ~] = positionToTorque(t, theta_ref_test, p);
tau_t_test = generateWristTremor(t, testTremorMag);

ReferenceTrajectory_test = @(x) interp1(t, theta_ref_test, x, 'pchip', 'extrap');
VoluntaryTorque_test     = @(x) interp1(t, tau_v_test,     x, 'pchip', 'extrap');
TremorSignal_test        = @(x) interp1(t, tau_t_test,     x, 'pchip', 'extrap');

theta = 0; theta_dot = 0;

tPlot           = zeros(1, nSteps-1);
tauExpertPlot   = zeros(1, nSteps-1);
tauNetworkPlot  = zeros(1, nSteps-1);
tauTremorPlot   = zeros(1, nSteps-1);

for i = 1:nSteps-1
    t_now  = t(i);
    t_next = t(i+1);

    theta_ref_now  = ReferenceTrajectory_test(t_now);
    theta_ref_next = ReferenceTrajectory_test(t_next);
    theta_ref_dot  = (theta_ref_next - theta_ref_now) / dt;

    % Expert torque (privileged -- uses tau_t directly, for comparison only)
    tau_expert = max(min(-TremorSignal_test(t_now), tauMax), -tauMax);

    % Network's predicted torque, using ONLY the observable state
    obsRaw  = [theta; theta_dot; theta_ref_now; theta_ref_dot];
    obsNormStep = (obsRaw - obsLow) ./ (obsHigh - obsLow);
    obsDL = dlarray(obsNormStep, 'CB');
    tau_network = double(extractdata(forward(net, obsDL))) * tauMax;   % undo tanh scaling

    tPlot(i)          = t_now;
    tauExpertPlot(i)   = tau_expert;
    tauNetworkPlot(i)  = tau_network;
    tauTremorPlot(i)   = TremorSignal_test(t_now);

    % Step the plant forward using the NETWORK's action (so the plotted
    % trajectory reflects what actually happens if this network drives
    % the system, not the expert's idealized rollout)
    x = [theta; theta_dot];
    h = dt;
    k1 = wristDynamicsLocal(t_now,       x,             tau_network, VoluntaryTorque_test, TremorSignal_test, p);
    k2 = wristDynamicsLocal(t_now + h/2, x + (h/2)*k1,  tau_network, VoluntaryTorque_test, TremorSignal_test, p);
    k3 = wristDynamicsLocal(t_now + h/2, x + (h/2)*k2,  tau_network, VoluntaryTorque_test, TremorSignal_test, p);
    k4 = wristDynamicsLocal(t_now + h,   x + h*k3,      tau_network, VoluntaryTorque_test, TremorSignal_test, p);
    x_next = x + (h/6)*(k1 + 2*k2 + 2*k3 + k4);

    theta     = x_next(1);
    theta_dot = x_next(2);
end

figure('Name', 'BC Pretraining: Torque Comparison', 'NumberTitle', 'off');
plot(tPlot, tauTremorPlot, ':', 'Color', [0.5 0.5 0.5], 'LineWidth', 1.2, 'DisplayName', 'Tremor torque \tau_t(t)');
hold on;
plot(tPlot, tauExpertPlot, '--', 'Color', [0.85 0.33 0.10], 'LineWidth', 1.5, 'DisplayName', 'Expert torque (-\tau_t, clipped)');
plot(tPlot, tauNetworkPlot, '-', 'Color', [0 0.45 0.74], 'LineWidth', 1.5, 'DisplayName', 'BC network torque (obs-only)');
xlabel('Time (s)');
ylabel('Torque (N\cdotm)');
title('Behavioral-Cloning Actor: Predicted Torque vs Expert vs Tremor Disturbance');
legend('Location', 'northeast');
grid on;

fprintf('Torque comparison plot generated for test episode (tremor magnitude = %.3f).\n', testTremorMag);

%% ---- Run 10 evaluation episodes: reference vs actual vs open-loop, + torques ----
% For each episode: roll out (a) open-loop (tau_control=0, tremor+voluntary
% only) and (b) network-driven (tau_control = BC network output) versions
% of the SAME episode (same tremor/trajectory draw), so the two can be
% compared directly against the clean reference. This mirrors the live
% plots used in the RL environment (updatePlot/updateTorquePlot), but
% here for the pretrained BC actor, before any RL fine-tuning.

numEvalEpisodes = 10;
fprintf('Running %d evaluation episodes with the trained BC network...\n', numEvalEpisodes);

for ep = 1:numEvalEpisodes
    tremorMag_ev = tremorMagRange(1) + diff(tremorMagRange)*rand();

    theta_ref_ev = generateWristTrajectory(t);
    [tau_v_ev, ~, ~] = positionToTorque(t, theta_ref_ev, p);
    tau_t_ev = generateWristTremor(t, tremorMag_ev);

    ReferenceTrajectory_ev = @(x) interp1(t, theta_ref_ev, x, 'pchip', 'extrap');
    VoluntaryTorque_ev     = @(x) interp1(t, tau_v_ev,     x, 'pchip', 'extrap');
    TremorSignal_ev        = @(x) interp1(t, tau_t_ev,     x, 'pchip', 'extrap');

    % --- Open-loop rollout (tau_control = 0), for visual baseline ---
    theta_ol = 0; theta_dot_ol = 0;
    thetaOpenLoopTrace = zeros(1, nSteps-1);
    for i = 1:nSteps-1
        t_now = t(i); h = dt;
        x = [theta_ol; theta_dot_ol];
        k1 = wristDynamicsLocal(t_now,       x,             0, VoluntaryTorque_ev, TremorSignal_ev, p);
        k2 = wristDynamicsLocal(t_now + h/2, x + (h/2)*k1,  0, VoluntaryTorque_ev, TremorSignal_ev, p);
        k3 = wristDynamicsLocal(t_now + h/2, x + (h/2)*k2,  0, VoluntaryTorque_ev, TremorSignal_ev, p);
        k4 = wristDynamicsLocal(t_now + h,   x + h*k3,      0, VoluntaryTorque_ev, TremorSignal_ev, p);
        x_next = x + (h/6)*(k1 + 2*k2 + 2*k3 + k4);
        theta_ol = x_next(1); theta_dot_ol = x_next(2);
        thetaOpenLoopTrace(i) = theta_ol;
    end

    % --- Network-driven rollout ---
    theta_nn = 0; theta_dot_nn = 0;
    thetaNetworkTrace = zeros(1, nSteps-1);
    thetaRefTrace      = zeros(1, nSteps-1);
    tauNetworkTrace    = zeros(1, nSteps-1);
    tauTremorTrace     = zeros(1, nSteps-1);

    for i = 1:nSteps-1
        t_now  = t(i);
        t_next = t(i+1);
        h = dt;

        theta_ref_now  = ReferenceTrajectory_ev(t_now);
        theta_ref_next = ReferenceTrajectory_ev(t_next);
        theta_ref_dot  = (theta_ref_next - theta_ref_now) / dt;

        obsRaw  = [theta_nn; theta_dot_nn; theta_ref_now; theta_ref_dot];
        obsNormStep = (obsRaw - obsLow) ./ (obsHigh - obsLow);
        obsDL = dlarray(obsNormStep, 'CB');
        tau_network = double(extractdata(forward(net, obsDL))) * tauMax;

        thetaRefTrace(i)   = theta_ref_now;
        thetaNetworkTrace(i) = theta_nn;
        tauNetworkTrace(i) = tau_network;
        tauTremorTrace(i)  = TremorSignal_ev(t_now);

        x = [theta_nn; theta_dot_nn];
        k1 = wristDynamicsLocal(t_now,       x,             tau_network, VoluntaryTorque_ev, TremorSignal_ev, p);
        k2 = wristDynamicsLocal(t_now + h/2, x + (h/2)*k1,  tau_network, VoluntaryTorque_ev, TremorSignal_ev, p);
        k3 = wristDynamicsLocal(t_now + h/2, x + (h/2)*k2,  tau_network, VoluntaryTorque_ev, TremorSignal_ev, p);
        k4 = wristDynamicsLocal(t_now + h,   x + h*k3,      tau_network, VoluntaryTorque_ev, TremorSignal_ev, p);
        x_next = x + (h/6)*(k1 + 2*k2 + 2*k3 + k4);

        theta_nn = x_next(1); theta_dot_nn = x_next(2);
    end

    % --- Plot: angle tracking (top) + torque comparison (bottom) ---
    figure('Name', sprintf('BC Eval Episode %d/%d (tremor mag=%.2f)', ep, numEvalEpisodes, tremorMag_ev), ...
           'NumberTitle', 'off', 'Position', [100 100 900 700]);

    subplot(2,1,1);
    plot(t(1:end-1), thetaRefTrace, '--b', 'LineWidth', 1.5, 'DisplayName', 'Reference \theta_{ref}');
    hold on;
    plot(t(1:end-1), thetaOpenLoopTrace, ':', 'Color', [0.4 0.4 0.4], 'LineWidth', 1.5, 'DisplayName', 'Open-loop \theta (no control)');
    plot(t(1:end-1), thetaNetworkTrace, '-r', 'LineWidth', 1.5, 'DisplayName', 'BC-network-driven \theta');
    xlabel('Time (s)'); ylabel('Angle (rad)');
    title(sprintf('Episode %d: Tracking (tremor mag = %.2f)', ep, tremorMag_ev));
    legend('Location', 'northwest'); grid on;

    subplot(2,1,2);
    plot(t(1:end-1), tauTremorTrace, ':', 'Color', [0.85 0.33 0.10], 'LineWidth', 1.2, 'DisplayName', 'Tremor torque \tau_t');
    hold on;
    plot(t(1:end-1), tauNetworkTrace, '-', 'Color', [0 0.45 0.74], 'LineWidth', 1.5, 'DisplayName', 'BC network torque');
    xlabel('Time (s)'); ylabel('Torque (N\cdotm)');
    title('Tremor Disturbance vs BC Network Control Torque');
    legend('Location', 'northeast'); grid on;
end

fprintf('Completed %d evaluation episodes with plots.\n', numEvalEpisodes);

%% ---- Local helper functions ----
function dState = wristDynamicsLocal(t, state, tau_control, VoluntaryTorque, TremorSignal, p)
    th = state(1);
    thdot = state(2);

    exp_arg = max(min(p.k3 * th, 20), -20);
    tau_p = p.k1*thdot + p.k0*th + p.k2*(exp(exp_arg) - 1);

    tau_v = VoluntaryTorque(t);
    tau_t = TremorSignal(t);

    thddot = (tau_control + tau_v + tau_t - 0.5*p.m*p.g*p.l*cos(th) + tau_p) / p.J;
    dState = [thdot; thddot];
end

function [loss, gradients] = modelLoss(net, X, Y)
    Ypred = forward(net, X);
    loss = mse(Ypred, Y);
    gradients = dlgradient(loss, net.Learnables);
end