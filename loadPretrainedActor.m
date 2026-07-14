%% loadPretrainedActor.m
% Extracts the actor structure from a fresh TD3 agent, targets ONLY fully
% connected parameters by sequential order, and updates them safely.

clear; clc;

%% 1. Initialize Your Environment and a Fresh Agent
p.m  = 0.43; p.l = 0.18; p.g = 9.8; p.J = 0.01;
p.k0 = -0.4; p.k1 = -0.2; p.k2 = 0.5; p.k3 = -1.3;

env = deepRLEnvironment(p);
agent = TD3AgentdeepRL(env); 

%% 2. Load the Pretrained Weights
if ~exist('pretrainedActorBC.mat', 'file')
    error('Could not find "pretrainedActorBC.mat". Run pretrainImitation.m first.');
end
load('pretrainedActorBC.mat', 'net', 'tauMax'); 

%% 3. Extract the Agent's Internal Actor Architecture
fprintf('Extracting RL Agent actor network structural model...\n');
actorObj = getActor(agent);
agentNet = getModel(actorObj); 

%% 4. Map the Pretrained Parameters (Targeting ONLY Fully Connected Layers)
fprintf('Filtering and mapping Dense/FullyConnected layer parameters...\n');

% Extract the internal structural component layer types
bcLayers     = net.Layers;
agentLayers  = agentNet.Layers;

% Find layer names that are specifically Fully Connected Layers
bcFCNames    = {bcLayers(arrayfun(@(l) isa(l, 'nnet.cnn.layer.FullyConnectedLayer'), bcLayers)).Name};
agentFCNames = {agentLayers(arrayfun(@(l) isa(l, 'nnet.cnn.layer.FullyConnectedLayer'), agentLayers)).Name};

% Determine exactly how many matching feedforward dense layers we can map
numLayersToMap = length(bcFCNames);

fprintf('Found %d Fully Connected layers in BC net. Syncing to the first %d dense layers in RL Agent...\n', ...
    numLayersToMap, numLayersToMap);

% Isolate the specific Learnables subset tables
bcTable  = net.Learnables;
agtTable = agentNet.Learnables;

for i = 1:numLayersToMap
    bcName  = bcFCNames{i};
    agtName = agentFCNames{i};
    
    % --- 1. Map Weights Row ---
    bcW_idx  = find(strcmp(bcTable.Layer, bcName) & strcmp(bcTable.Parameter, 'Weights'));
    agtW_idx = find(strcmp(agtTable.Layer, agtName) & strcmp(agtTable.Parameter, 'Weights'));
    
    if ~isempty(bcW_idx) && ~isempty(agtW_idx)
        agentNet.Learnables.Value{agtW_idx} = net.Learnables.Value{bcW_idx};
    end
    
    % --- 2. Map Biases Row ---
    bcB_idx  = find(strcmp(bcTable.Layer, bcName) & strcmp(bcTable.Parameter, 'Bias'));
    agtB_idx = find(strcmp(agtTable.Layer, agtName) & strcmp(agtTable.Parameter, 'Bias'));
    
    if ~isempty(bcB_idx) && ~isempty(agtB_idx)
        agentNet.Learnables.Value{agtB_idx} = net.Learnables.Value{bcB_idx};
    end
end

%% 5. Re-integrate and Save the Boosted Agent
fprintf('Updating agent with pretrained policy layer parameters...\n');
actorObj = setModel(actorObj, agentNet);
agent    = setActor(agent, actorObj);

if ~exist('savedAgents', 'dir')
    mkdir('savedAgents');
end
save('savedAgents/initialized_bc_td3_agent.mat', 'agent');
fprintf('Integration successful! Boosted agent saved to "savedAgents/initialized_bc_td3_agent.mat".\n');