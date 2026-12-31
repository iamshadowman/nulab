% Exact Counts (k) and Observed Frequencies from your table
k = (1:17)';
obs = [3; 10; 21; 39; 45; 71; 72; 77; 60; 36; 27; 21; 8; 6; 3; 0; 1];

% Fit Poisson distribution using frequency weights
pd = fitdist(k, 'Poisson', 'Frequency', obs);

% Calculate expected frequencies and statistics
N = sum(obs);
lambda = pd.lambda;
expected_freq = N * pdf(pd, k);

% Display summary statistics
fprintf('Total Observations (N): %d\n', N);
fprintf('Fitted Mean (Lambda): %.4f\n', lambda);
fprintf('Fitted Std Dev: %.4f\n\n', std(pd));

% Display comparison table
T = table(k, obs, expected_freq, 'VariableNames', {'Counts_k', 'Observed', 'Poisson_Fit'});
disp(T);

% Plot observed histogram bars vs. theoretical Poisson curve
figure;
bar(k, obs, 1, 'FaceColor', [0.75 0.85 0.95], 'EdgeColor', 'k');
hold on;
plot(k, expected_freq, 'ro-', 'LineWidth', 2, 'MarkerFaceColor', 'r');
xlabel('Counts (k)');
ylabel('Frequency');
title(sprintf('Poisson Fit (\\lambda = %.4f)', lambda));
legend('Experimental Data', 'Theoretical Poisson Fit');
xticks(1:17);
grid on;
hold off;
