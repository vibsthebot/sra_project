%% loadPretrainedActor.m
% Extracts the actor structure from a fresh, feedforward TD3 agent,
% maps the pretrained feedforward behavioral cloning weights by layer 
% position, and re-integrates the parameters into a boosted RL agent.

clear; clc;

%% 1. Initialize Your Environment and a Fresh Agent
fprintf('Initializing environment and fresh feedforward TD3 Agent...\n');
p.m  = 0.43; p.l = 0.18; p.g = 9.8; p.J = 0.01;
p.k0 = -0.4; p.k1 = -0.2; p.k2 = 0.5; p.k3 = -1.3;

env = deepRLEnvironment(p);
agent = TD3AgentdeepRL(env); 

%% 2. Load the Pretrained Weights
pretrainedFile = 'pretrainedActorBC.mat';
if ~exist(pretrainedFile, 'file')
    error('Could not find "%s". Run pretrainImitation.m first.', pretrainedFile);
end
load(pretrainedFile, 'net', 'obsLow', 'obsHigh', 'tauMax'); 

%% 3. Extract the Agent's Internal Actor Architecture
fprintf('Extracting RL Agent actor network structural model...\n');
actorObj = getActor(agent);
agentNet = getModel(actorObj); 

%% 4. Map the Pretrained Parameters (Direct Feedforward Alignment)
fprintf('Mapping feedforward behavioral cloning weights to TD3 actor...\n');

bcTable  = net.Learnables;
agtTable = agentNet.Learnables;

% Extract unique layer names in order for both networks to handle 1-to-1 matching
bcLayers    = unique(bcTable.Layer, 'stable');
agentLayers = unique(agtTable.Layer, 'stable');

% Map the 3 learnable feedforward layers: fc1, fc2, and fc_out
% (The agent's 4th layer is the automated internal torque scaling block)
numLayersToMap = 3; 

for i = 1:numLayersToMap
    bcLayerName    = bcLayers{i};
    agentLayerName = agentLayers{i};
    
    % --- 1. Map Weights ---
    bcW_idx  = find(strcmp(bcTable.Layer, bcLayerName) & strcmp(bcTable.Parameter, 'Weights'));
    agtW_idx = find(strcmp(agtTable.Layer, agentLayerName) & strcmp(agtTable.Parameter, 'Weights'));
    
    if ~isempty(bcW_idx) && ~isempty(agtW_idx)
        agentNet.Learnables.Value{agtW_idx} = bcTable.Value{bcW_idx};
    else
        warning('Could not find weight match for BC layer: %s', bcLayerName);
    end
    
    % --- 2. Map Biases ---
    bcB_idx  = find(strcmp(bcTable.Layer, bcLayerName) & strcmp(bcTable.Parameter, 'Bias'));
    agtB_idx = find(strcmp(agtTable.Layer, agentLayerName) & strcmp(agtTable.Parameter, 'Bias'));
    
    if ~isempty(bcB_idx) && ~isempty(agtB_idx)
        agentNet.Learnables.Value{agtB_idx} = bcTable.Value{bcB_idx};
    else
        warning('Could not find bias match for BC layer: %s', bcLayerName);
    end
end

%% 5. Re-integrate and Save the Boosted Agent
fprintf('Updating agent with pretrained policy layer parameters...\n');
actorObj = setModel(actorObj, agentNet);
agent    = setActor(agent, actorObj);

if ~exist('savedAgents', 'dir')
    mkdir('savedAgents');
end

savePath = 'savedAgents/initialized_bc_td3_agent.mat';
save(savePath, 'agent');
fprintf('Integration successful! Feedforward boosted agent saved to "%s".\n', savePath);