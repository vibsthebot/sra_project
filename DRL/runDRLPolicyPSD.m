%% runImitationPolicy.m
%
% Runs the behavioral-cloning pretrained network directly against the
% REAL deepRLEnvironment, calculates the Tremor Percentage Reduction (R),
% computes/plots Power Spectral Density (PSD) analysis, and exports figure graphs.
%
% TWO MODES:
% export = true  -> numEpisodes forced to 1, generates paper figures (Figs 6-10)
% export = false -> runs numEpisodesStats episodes, no figures, just stats

clear; clc; close all;

%% Config 
pretrainedFile = 'pretrainedActorBC.mat';
numEpisodesStats     = 50;   % used only when export = false
pauseBetweenEpisodes = 0;    % Set to > 0 if you want live plot delays
export = false;              % Toggle: true = generate figures, false = batch stats

if export
    numEpisodes = 1;
else
    numEpisodes = numEpisodesStats;
end

if export && ~exist('graphs', 'dir')
    mkdir('graphs');
end

%% Physical Parameters 
p.m  = 0.43; p.l  = 0.18; p.g  = 9.8; p.J  = 0.01;
p.k0 = -0.4; p.k1 = -0.2; p.k2 = 0.5; p.k3 = -1.3;

%% Load Pretrained Network 
if ~isfile(pretrainedFile)
    error('%s not found. Run pretrainImitation.m first.', pretrainedFile);
end
S = load(pretrainedFile, 'net', 'obsLow', 'obsHigh', 'tauMax');
net = S.net;
obsLow = S.obsLow;
obsHigh = S.obsHigh;
tauMax_bc = S.tauMax;

%% Create Environment 
env = deepRLEnvironment(p);
env.ForceZeroControl = false;
env.PlotPauseSeconds = pauseBetweenEpisodes;

env.ExportGraphs = false;

actInfo = getActionInfo(env);
if abs(tauMax_bc - actInfo.UpperLimit) > 1e-6
    warning(['tauMax mismatch: BC pretraining used %.4f, environment uses %.4f. ' ...
        'Network torque output will be scaled incorrectly.'], ...
        tauMax_bc, actInfo.UpperLimit);
end

%% Run Episodes
episodeRewards    = zeros(1, numEpisodes);
episodeReductions = zeros(1, numEpisodes); % Array to store R per episode

PeakAtten_results = nan(1, numEpisodes);   % dB reduction at tremor peak
BandPower_results = nan(1, numEpisodes);   % % reduction in 4-8 Hz band power

for ep = 1:numEpisodes
    if export
        randomSeed = 9;   % fixed seed used only for the illustrative figure-export run
    else
        randomSeed = ep;  % seeds 1..50 for the batch statistics run
    end
    rng(randomSeed);

    obs = reset(env, randomSeed);
    isDone = false;
    totalReward = 0;
    stepCount = 0;

    % --- Initialize metric accumulators ---
    sum_a = 0;
    sum_t = 0;
    sum_abs_tremor = 0;

    % --- Initialize trajectory logs for script-level PSD plots ---
    log_time           = [];
    log_theta_actual   = [];
    log_theta_ref      = [];
    log_theta_openloop = [];

    while ~isDone
        % Normalize observation and query network
        obsNorm = (obs - obsLow) ./ (obsHigh - obsLow);
        obsDL   = dlarray(obsNorm, 'CB');

        % Query network action output
        action = double(extractdata(forward(net, obsDL))) * tauMax_bc;

        [obs, reward, isDone, ~] = step(env, action);
        totalReward = totalReward + reward;
        stepCount   = stepCount + 1;
        currentTime = stepCount * env.dt;

        % --- Extract Trajectory Values ---
        o = obs(1);       % Actual angle (theta)
        v = obs(3);       % Target voluntary angle (theta_ref)
        ol = env.OpenLoopTrajectory(currentTime);

        % Record trajectories for local analysis
        log_time(end+1)           = currentTime;
        log_theta_actual(end+1)   = o;
        log_theta_ref(end+1)      = v;
        log_theta_openloop(end+1) = ol;

        t = env.TremorSignal(currentTime);

        % Accumulate deviations for Tremor Reduction (R)
        sum_a          = sum_a + abs(ol - o);
        sum_t          = sum_t + abs(ol - v);
        sum_abs_tremor = sum_abs_tremor + abs(t);
    end

    % --- Calculate Tremor Percentage Reduction (R) ---
    if sum_t > 0
        R = 1 - (sum_a / sum_t);
    else
        R = 0;
    end

    episodeRewards(ep)    = totalReward;
    episodeReductions(ep) = R * 100;

    fprintf('Episode %2d/%2d | Reward: %7.2f | Steps: %d | Tremor Reduction (R): %6.2f%%\n', ...
        ep, numEpisodes, totalReward, stepCount, episodeReductions(ep));

    % PSD QUANTIFICATION (runs every episode, export or not - this is cheap,
    % no figures are created here, just numbers)
    try
        Fs = 1 / env.dt; % Sampling frequency (40 Hz)
        [pxx_ol, f_psd] = pwelch(log_theta_openloop - mean(log_theta_openloop), [], [], [], Fs);
        [pxx_bc, ~]     = pwelch(log_theta_actual - mean(log_theta_actual), [], [], [], Fs);

        tremorBand = f_psd >= 4 & f_psd <= 8;
        if ~any(tremorBand)
            error('No frequency bins fell within the 4-8 Hz tremor band (episode too short?).');
        end

        % --- Peak attenuation at tremor band (dB) ---
        peak_ol_dB = max(10*log10(pxx_ol(tremorBand)));
        peak_bc_dB = max(10*log10(pxx_bc(tremorBand)));
        peakAtten_dB = peak_ol_dB - peak_bc_dB;

        % --- Tremor-band power reduction (%) ---
        P_ol_band = trapz(f_psd(tremorBand), pxx_ol(tremorBand));
        P_bc_band = trapz(f_psd(tremorBand), pxx_bc(tremorBand));
        bandPowerReduction_pct = 100 * (1 - P_bc_band / P_ol_band);

        PeakAtten_results(ep) = peakAtten_dB;
        BandPower_results(ep) = bandPowerReduction_pct;

        fprintf('Episode %2d/%2d | Tremor-band Peak Attenuation: %.2f dB\n', ep, numEpisodes, peakAtten_dB);
        fprintf('Episode %2d/%2d | Tremor-band Power Reduction: %.2f%%\n', ep, numEpisodes, bandPowerReduction_pct);
    catch ME
        warning('Episode %d: PSD quantification failed (%s). Skipping this episode''s PSD stats.', ep, ME.message);
    end

    % FIGURE EXPORT (only runs when export = true, i.e. numEpisodes == 1)
    if export
        fig_opts = {'Units', 'pixels', 'Position', [100, 100, 800, 450]};

        % --- 1. Combined Trajectory Plot ---
        figure('Name', sprintf('Wrist Trajectory Simulation (Episode %d)', ep), 'Color', 'w', fig_opts{:}); clf;
        plot(log_time, log_theta_ref, 'b-', 'LineWidth', 2); hold on;
        plot(log_time, log_theta_openloop, 'Color', [1 0.5 0], 'LineWidth', 2);
        plot(log_time, log_theta_actual, 'r-', 'LineWidth', 2);
        xlabel('Time (s)');
        ylabel('Position (rad)');
        title('Wrist Trajectory Simulation (DRL Control)');
        grid on;
        ax = gca; ax.Units = 'normalized'; ax.Position = [0.12 0.15 0.80 0.75];
        legend('Voluntary Reference', 'Open Loop (With Tremor)', 'Closed Loop (DRL Output)', 'Location', 'northeast');
        exportgraphics(gcf, 'graphs/wristTrajectoryCombined.png', 'Resolution', 300, 'Padding', 'figure');
        close(gcf);

        % --- 2. Reference vs DRL Output Plot ---
        figure('Name', sprintf('Reference vs DRL Output (Episode %d)', ep), 'Color', 'w', fig_opts{:}); clf;
        plot(log_time, log_theta_ref, 'b-', 'LineWidth', 2); hold on;
        plot(log_time, log_theta_actual, 'r-', 'LineWidth', 2);
        xlabel('Time (s)');
        ylabel('Position (rad)');
        title('Voluntary Reference vs. DRL Output');
        grid on;
        ax = gca; ax.Units = 'normalized'; ax.Position = [0.12 0.15 0.80 0.75];
        legend('Voluntary Reference', 'Closed Loop (DRL Output)', 'Location', 'northeast');
        exportgraphics(gcf, 'graphs/wristReferenceVsDRL.png', 'Resolution', 300, 'Padding', 'figure');
        close(gcf);

        % --- 3. Power Spectral Density (PSD) Plot ---
        [pxx_ref, ~] = pwelch(log_theta_ref - mean(log_theta_ref), [], [], [], Fs);

        figure('Name', sprintf('PSD Analysis (Episode %d)', ep), 'Color', 'w', fig_opts{:}); clf;
        plot(f_psd, 10*log10(pxx_ol), 'Color', [1 0.5 0], 'LineWidth', 2); hold on;
        plot(f_psd, 10*log10(pxx_bc), 'r-', 'LineWidth', 2);
        plot(f_psd, 10*log10(pxx_ref), 'b--', 'LineWidth', 1.5);

        xline(4, 'k:', 'LineWidth', 1.2, 'HandleVisibility', 'off');
        xline(8, 'k:', 'LineWidth', 1.2, 'HandleVisibility', 'off');

        xlabel('Frequency (Hz)');
        ylabel('Power Spectral Density (dB/Hz)');
        title('Power Spectral Density (PSD): Without DRL vs With DRL Feedback');
        xlim([0 Fs/2]);
        grid on;

        ax = gca; ax.Units = 'normalized'; ax.Position = [0.12 0.15 0.80 0.75];
        legend('Without DRL (Open Loop)', 'With DRL (Closed Loop)', 'Voluntary Reference', 'Location', 'northeast');
        exportgraphics(gcf, 'graphs/wristPSD_DRL.png', 'Resolution', 300, 'Padding', 'figure');
        close(gcf);

        fprintf('Figures saved to graphs/ for episode %d.\n', ep);
    end
end

%% Calculate Stats and 95% Confidence Intervals
mean_R = mean(episodeReductions);
std_R  = std(episodeReductions);
sem_R  = std_R / sqrt(numEpisodes);
margin_of_error_R = 1.96 * sem_R;
ci_lower_R = mean_R - margin_of_error_R;
ci_upper_R = mean_R + margin_of_error_R;

mean_rew = mean(episodeRewards);
std_rew  = std(episodeRewards);
sem_rew  = std_rew / sqrt(numEpisodes);
margin_of_error_rew = 1.96 * sem_rew;
ci_lower_rew = mean_rew - margin_of_error_rew;
ci_upper_rew = mean_rew + margin_of_error_rew;

% PSD stats: use only episodes where quantification succeeded (omitnan)
validPSD = ~isnan(PeakAtten_results);
nValidPSD = sum(validPSD);

mean_PeakAtten = mean(PeakAtten_results(validPSD));
std_PeakAtten  = std(PeakAtten_results(validPSD));
sem_PeakAtten  = std_PeakAtten / sqrt(nValidPSD);
margin_of_error_PeakAtten = 1.96 * sem_PeakAtten;
ci_lower_PeakAtten = mean_PeakAtten - margin_of_error_PeakAtten;
ci_upper_PeakAtten = mean_PeakAtten + margin_of_error_PeakAtten;

mean_BandPower = mean(BandPower_results(validPSD));
std_BandPower  = std(BandPower_results(validPSD));
sem_BandPower  = std_BandPower / sqrt(nValidPSD);
margin_of_error_BandPower = 1.96 * sem_BandPower;
ci_lower_BandPower = mean_BandPower - margin_of_error_BandPower;
ci_upper_BandPower = mean_BandPower + margin_of_error_BandPower;

fprintf('\n======================= FINAL RESULTS =======================\n');
fprintf('Mean Reward over %d episode(s): %.4f (std: %.4f)\n', ...
    numEpisodes, mean_rew, std_rew);
fprintf('Reward 95%% CI                 : [%.4f, %.4f]\n', ...
    ci_lower_rew, ci_upper_rew);
fprintf('-------------------------------------------------------------\n');
fprintf('Mean Tremor Reduction (R)     : %.2f%% (std: %.2f%%)\n', ...
    mean_R, std_R);
fprintf('Tremor Reduction 95%% CI       : [%.2f%%, %.2f%%]\n', ...
    ci_lower_R, ci_upper_R);
fprintf('-------------------------------------------------------------\n');
fprintf('PSD stats computed from %d/%d valid episodes\n', nValidPSD, numEpisodes);
fprintf('Mean Tremor-band Peak Attenuation : %.2f dB (std: %.2f dB)\n', ...
    mean_PeakAtten, std_PeakAtten);
fprintf('Peak Attenuation 95%% CI           : [%.2f dB, %.2f dB]\n', ...
    ci_lower_PeakAtten, ci_upper_PeakAtten);
fprintf('-------------------------------------------------------------\n');
fprintf('Mean Tremor-band Power Reduction  : %.2f%% (std: %.2f%%)\n', ...
    mean_BandPower, std_BandPower);
fprintf('Band Power Reduction 95%% CI       : [%.2f%%, %.2f%%]\n', ...
    ci_lower_BandPower, ci_upper_BandPower);
fprintf('=============================================================\n');