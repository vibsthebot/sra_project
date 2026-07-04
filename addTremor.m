function theta_d = addTremor(f_base, dt, T, freq1_range, freq2_range, mag)

    t = (0:dt:T)';     % MUST match main script logic
    N = length(t);

    % base signal
    base = f_base(t);

    % frequencies
    f1 = freq1_range(1) + (freq1_range(2)-freq1_range(1))*rand;
    f2 = freq2_range(1) + (freq2_range(2)-freq2_range(1))*rand;

    % waves
    wave1 = sin(2*pi*f1*t);
    wave2 = sin(2*pi*f2*t);

    % amplitudes
    a1 = 10^((rand*5 - 5)/20);
    a2 = 10^((rand*10 - 20)/20);

    tremor = mag * (a1*wave1 + a2*wave2);
    noise = 0.001 * rand(size(t));

    theta_d = base + tremor + noise;

    theta_d = theta_d(:);

    % HARD SAFETY (prevents your crash again)
    assert(length(theta_d) == N, "addTremor output mismatch");
end