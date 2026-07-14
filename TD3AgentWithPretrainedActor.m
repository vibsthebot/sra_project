%% TD3AgentWithPretrainedActor.m
%
% Builds an rlTD3Agent whose ACTOR is explicitly constructed to match the
% architecture used in pretrainImitation.m (obs -> fc256 -> relu -> fc256
% -> relu -> fc1 -> tanh -> scale), then loads the behavioral-cloning
% weights from pretrainedActorBC.mat directly into it.
%
% This sidesteps the fragile "match auto-generated actor layers by name"
% approach from loadPretrainedActor.m -- here the actor network is hand-
% built with the SAME layer graph as the BC network, so the learnable
% parameter tables line up exactly and the copy is a straightforward,
% verifiable operation rather than a best-effort guess.
%
% The critic networks are NOT pretrained (there's no straightforward
% "expert Q-value" to imitate), so they start from a standard random
% initialization as usual -- only the actor gets the warm start.

function agent = TD3AgentWithPretrainedActor(env, pretrainedFile)
    if nargin < 2
        pretrainedFile = 'pretrainedActorBC.mat';
    end

    obsInfo = getObservationInfo(env);
    actInfo = getActionInfo(env);
    tauMax = actInfo.UpperLimit;

    %% ---- Load BC-pretrained weights ----
    S = load(pretrainedFile, 'net', 'obsLow', 'obsHigh', 'tauMax');
    bcNet = S.net;

    % Sanity check: the tauMax used during BC pretraining should match
    % this environment's action bounds, or the loaded torque scale will
    % be wrong.
    if abs(S.tauMax - tauMax) > 1e-6
        warning(['tauMax mismatch: pretraining used %.4f, this env uses %.4f. ' ...
                 'Actor output scaling will be inconsistent -- re-run ' ...
                 'pretrainImitation.m with the correct tauMax, or rescale here.'], ...
                 S.tauMax, tauMax);
    end

    %% ---- Build actor network with IDENTICAL architecture to bcNet ----
    % Must match pretrainImitation.m's layers exactly (names + sizes) so
    % learnable parameters can be copied directly, index-for-index.
    actorLayers = [
        featureInputLayer(numel(obsInfo.LowerLimit), 'Name', 'obs')
        fullyConnectedLayer(256, 'Name', 'fc1')
        reluLayer('Name', 'relu1')
        fullyConnectedLayer(256, 'Name', 'fc2')
        reluLayer('Name', 'relu2')
        fullyConnectedLayer(1, 'Name', 'fc_out')
        tanhLayer('Name', 'tanh_out')
        % Scale tanh's [-1,1] output to the actor's real torque range.
        % functionLayer requires Deep Learning Toolbox R2021b+; if
        % unavailable in your release, use a custom layer instead.
        functionLayer(@(x) x .* tauMax, 'Name', 'scale_out')
    ];

    actorNet = dlnetwork(layerGraph(actorLayers));

    %% ---- Copy BC weights into the actor network ----
    % Since layer names/sizes are identical to pretrainImitation.m (minus
    % the added scale_out layer, which has no learnable parameters), this
    % copy is a direct, verifiable name-matched assignment -- not a
    % best-effort shape-matching guess.
    actorLearnables = actorNet.Learnables;
    bcLearnables = bcNet.Learnables;

    assert(height(actorLearnables) == height(bcLearnables), ...
        ['Learnable parameter count mismatch between actor and BC network -- ' ...
         'architectures no longer match. Check that actorLayers here exactly ' ...
         'mirrors the layers list in pretrainImitation.m.']);

    for i = 1:height(bcLearnables)
        matchRow = strcmp(actorLearnables.Layer, bcLearnables.Layer(i)) & ...
                   strcmp(actorLearnables.Parameter, bcLearnables.Parameter(i));
        assert(any(matchRow), 'No matching layer/parameter found for %s.%s', ...
            bcLearnables.Layer(i), bcLearnables.Parameter(i));
        actorLearnables.Value(matchRow) = bcLearnables.Value(i);
    end

    actorNet.Learnables = actorLearnables;
    fprintf('Copied %d learnable parameter tensors from BC network into actor.\n', height(bcLearnables));

    %% ---- Wrap as an rlContinuousDeterministicActor ----
    actor = rlContinuousDeterministicActor(actorNet, obsInfo, actInfo, ...
        'ObservationInputNames', 'obs');

    %% ---- Build critics (standard random init -- no pretraining available) ----
    % Twin critics for TD3. Built via a helper function so each gets its
    % own independent random initialization (avoids the "extract .Layers
    % and rebuild" approach, which fails because a flattened multi-input
    % layerGraph produces more than one input layer in the array).
    critic1Net = buildCriticNetwork(numel(obsInfo.LowerLimit), numel(actInfo.LowerLimit));
    critic2Net = buildCriticNetwork(numel(obsInfo.LowerLimit), numel(actInfo.LowerLimit));

    critic1 = rlQValueFunction(critic1Net, obsInfo, actInfo, ...
        'ObservationInputNames', 'obs', 'ActionInputNames', 'act');
    critic2 = rlQValueFunction(critic2Net, obsInfo, actInfo, ...
        'ObservationInputNames', 'obs', 'ActionInputNames', 'act');

    %% ---- TD3 agent options (same tuned values from earlier in this project) ----
    totalEpisodes = 500;
    stepsPerEpisode = 400;
    totalSteps = totalEpisodes * stepsPerEpisode;

    agentOpts = rlTD3AgentOptions();

    targetFractionRemaining = 0.15;
    decayHorizon = 0.75 * totalSteps;
    varianceDecayRate = -log(targetFractionRemaining) / decayHorizon;

    agentOpts.ExplorationModel.Variance = 0.3 * tauMax;
    agentOpts.ExplorationModel.VarianceDecayRate = varianceDecayRate;
    agentOpts.ExplorationModel.VarianceMin = 0.03 * tauMax;

    agentOpts.PolicyUpdateFrequency = 2;
    agentOpts.TargetSmoothFactor = 0.005;
    agentOpts.TargetPolicySmoothModel.Variance = 0.1 * tauMax;
    agentOpts.TargetPolicySmoothModel.LowerLimit = -0.5 * tauMax;
    agentOpts.TargetPolicySmoothModel.UpperLimit =  0.5 * tauMax;

    agentOpts.ActorOptimizerOptions.LearnRate = 1e-4;
    agentOpts.CriticOptimizerOptions(1).LearnRate = 2e-5;
    agentOpts.CriticOptimizerOptions(2).LearnRate = 2e-5;

    agentOpts.ActorOptimizerOptions.GradientThreshold = 1;
    agentOpts.CriticOptimizerOptions(1).GradientThreshold = 1;
    agentOpts.CriticOptimizerOptions(2).GradientThreshold = 1;

    agentOpts.MiniBatchSize = 128;
    agentOpts.ExperienceBufferLength = 1e6;
    agentOpts.SampleTime = env.dt;
    agentOpts.DiscountFactor = 0.99;

    %% ---- Construct the TD3 agent with the pretrained actor ----
    agent = rlTD3Agent(actor, [critic1, critic2], agentOpts);

    fprintf('TD3 agent constructed with BC-pretrained actor. Critics initialized fresh.\n');
end

%% ---- Helper: build one independently-initialized critic network ----
function criticNet = buildCriticNetwork(numObs, numAct)
    statePath = [
        featureInputLayer(numObs, 'Name', 'obs')
        fullyConnectedLayer(256, 'Name', 'fc_obs')
    ];
    actionPath = [
        featureInputLayer(numAct, 'Name', 'act')
        fullyConnectedLayer(256, 'Name', 'fc_act')
    ];
    commonPath = [
        additionLayer(2, 'Name', 'add')
        reluLayer('Name', 'relu_common')
        fullyConnectedLayer(256, 'Name', 'fc_common')
        reluLayer('Name', 'relu_common2')
        fullyConnectedLayer(1, 'Name', 'q_out')
    ];

    criticGraph = layerGraph(statePath);
    criticGraph = addLayers(criticGraph, actionPath);
    criticGraph = addLayers(criticGraph, commonPath);
    criticGraph = connectLayers(criticGraph, 'fc_obs', 'add/in1');
    criticGraph = connectLayers(criticGraph, 'fc_act', 'add/in2');

    criticNet = dlnetwork(criticGraph);
end