%% TD3 AGENT (revised, with RNN)
function agent = TD3AgentdeepRL(env)
    obsInfo = getObservationInfo(env);
    actInfo = getActionInfo(env);

    % --- Total training budget (must match trainDeepRL settings) ---
    totalEpisodes = 500;
    stepsPerEpisode = 400;
    totalSteps = totalEpisodes * stepsPerEpisode;   % 200,000

    agtInitOpts = rlAgentInitializationOptions(NumHiddenUnit=256, UseRNN=true);
    agtInitOpts.Normalization = 'rescale-zero-one';

    agentOpts = rlTD3AgentOptions();
    tauMax = actInfo.UpperLimit;

    % --- Exploration noise schedule ---
    targetFractionRemaining = 0.15;
    decayHorizon = 0.75 * totalSteps;
    varianceDecayRate = -log(targetFractionRemaining) / decayHorizon;

    agentOpts.ExplorationModel.Variance = 0.3 * tauMax;
    agentOpts.ExplorationModel.VarianceDecayRate = varianceDecayRate;   % ~1.27e-5 for 200k steps
    agentOpts.ExplorationModel.VarianceMin = 0.03 * tauMax;

    % --- TD3-specific stability settings ---
    agentOpts.PolicyUpdateFrequency = 2;
    agentOpts.TargetSmoothFactor = 0.005;
    agentOpts.TargetPolicySmoothModel.Variance = 0.1 * tauMax;
    agentOpts.TargetPolicySmoothModel.LowerLimit = -0.5 * tauMax;
    agentOpts.TargetPolicySmoothModel.UpperLimit =  0.5 * tauMax;

    % --- Recurrent network requirement ---
    % Required whenever UseRNN=true: tells TD3 how many consecutive
    % transitions to unroll through per training update, so the LSTM
    % can build up hidden state (i.e., infer tremor phase) instead of
    % training on isolated single-step transitions.
    % At dt = 1/40 s, a 4-8 Hz tremor cycle spans ~5-10 steps
    agentOpts.SequenceLength = 32;

    % --- Learning rates ---
    agentOpts.ActorOptimizerOptions.LearnRate = 5e-5;          % unchanged
    agentOpts.CriticOptimizerOptions(1).LearnRate = 1e-4;      % lowered from 1e-4
    agentOpts.CriticOptimizerOptions(2).LearnRate = 1e-4;      % lowered from 1e-4 (TD3 has 2 critics)

    agentOpts.ActorOptimizerOptions.GradientThreshold = 1;
    agentOpts.CriticOptimizerOptions(1).GradientThreshold = 1;
    agentOpts.CriticOptimizerOptions(2).GradientThreshold = 1;

    agentOpts.MiniBatchSize = 128;
    agentOpts.ExperienceBufferLength = 1e6;
    agentOpts.SampleTime = env.dt;
    agentOpts.DiscountFactor = 0.99;

    agent = rlTD3Agent(obsInfo, actInfo, agtInitOpts, agentOpts);
end