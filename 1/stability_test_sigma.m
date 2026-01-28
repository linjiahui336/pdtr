clc;
clear all;
 load('cp_results.mat');
% load('plot_data_compare_sigma.mat');
x_star = xcp(end);
y_star = ycp(end);
opts.theta =0;
num_trials = 10;
M=37*8;
N=37*8;
%tau = 0.06;
sigma_set = 10;
%sigma_set = [0.99,0.8,0.7,0.6,0.5];

average_iter_ppdtr = zeros(sigma_set,1);
max_iter_ppdtr = zeros(sigma_set,1);
min_iter_ppdtr = zeros(sigma_set,1);
average_time_ppdtr = zeros(sigma_set,1);
max_time_ppdtr = zeros(sigma_set,1);
min_time_ppdtr = zeros(sigma_set,1);

average_iter_cp = zeros(sigma_set,1);
max_iter_cp = zeros(sigma_set,1);
min_iter_cp = zeros(sigma_set,1);
average_time_cp = zeros(sigma_set,1);
max_time_cp = zeros(sigma_set,1);
min_time_cp = zeros(sigma_set,1);
%sigma_index = 1;
for i = 1:10
    
  %sigma_index = 0.95*sigma_index;
  sigma = 0.01*i;
  fprintf('=== 测试维度 %d/%d: sigma=%d', i, sigma);
  iter_counts_ppdtr = zeros(1, num_trials);
  times_ppdtr = zeros(1, num_trials);
  iter_counts_cp = zeros(1, num_trials);
  times_cp = zeros(1, num_trials);
for trial = 1:num_trials
     if mod(trial, 2) == 0 || trial == 1
            fprintf('   Trial %d/%d...\n', trial, num_trials);
     end
     rng(trial);
    A = triu(randn(M,N));
    x = 0.2*ones(N,1);
    y = 0.2*ones(M,1);                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     
[Lf,f,gradf,hessf] = fFunction(N); %f(x) 的函数值，梯度，海瑟阵
[Lg,g,gradg,hessg] = gFunction(M); %g(y) 的函数值，梯度，海瑟阵
 opts.rho = 1.99; %矫正步步长的松弛参数
  opts.eta1 = 1.35; %调整信赖域半径的参数
  opts.eta2 = 2.5; %调整信赖域半径的参数
  opts.Deltax = 10;%初始信赖域半径
  opts.Deltay = 10;
  opts.c = 0; % \|H^k_x - \nabla^2 f(x^k)\| <= c 海瑟阵的近似误差
  opts.Lf = Lf; %f 海塞阵的lipschitz系数
  opts.Lg = Lg; %g 海塞阵的lipschitz系数
  opts.L = norm(A,2);
  opts.TOLx = 1e-6;
  opts.TOLy = 1e-6;
  opts.N=N;
  opts.M = M;
  %% 矫正矩阵W
% %稀疏矩阵
 density = 0.3; % 稀疏度
 B = sprand(M+N, M+N, density);% 创建一个稀疏随机矩阵
 B = (B + B')/2 ;% 确保矩阵是对称的
 B = B + 50* speye(M+N);
 isPositiveDefinite = all(eig(full(B)) > 0);% 检查正定性
 opts.W=B; % 应该输出 true
 opts.Win = inv(opts.W);
 %% 比较the partial primal-dual trust region method 和 CP 对于不同的 sigma 的影响


%sigma = sigma_index/(tau*norm(A'*A));
tau = 0.99/(sigma*norm(A'*A));
[xcp,ycp,grad_norm_cp,cputimes_cp,iter_k_cp,iiter_x_cp,iiter_y_cp,dis_cp] = CP(x,y,tau,sigma,A,opts,2000,x_star,y_star);
[xppdtr,yppdtr,grad_norm_ppdtr,cputimes_ppdtr,iter_k_ppdtr,iiter_x_ppdtr,iiter_y_ppdtr,dis_ppdtr] = ppdtr(x,y,A,opts,sigma,2000,x_star,y_star);

iter_counts_ppdtr(trial) = iter_k_ppdtr;
times_ppdtr(trial) = cputimes_ppdtr(iter_k_ppdtr);

iter_counts_cp(trial) = iter_k_cp;
times_cp(trial) = cputimes_cp(iter_k_cp);
end

average_iter_cp(i) = mean(iter_counts_cp);
max_iter_cp(i) = max(iter_counts_cp);
min_iter_cp(i) = min(iter_counts_cp);

average_time_cp(i) = mean(times_cp);
max_time_cp(i) = max(times_cp);
min_time_cp(i) = min(times_cp);

average_iter_ppdtr(i) = mean(iter_counts_ppdtr);
max_iter_ppdtr(i) = max(iter_counts_ppdtr);
min_iter_ppdtr(i) = min(iter_counts_ppdtr);

average_time_ppdtr(i) = mean(times_ppdtr);
max_time_ppdtr(i) = max(times_ppdtr);
min_time_ppdtr(i) = min(times_ppdtr);
end


 %% 保存数据
% 修正注释格式：将行尾注释移到cell数组外，保证语法正确
% save_vars = {
%     'plot_num',          ...  
%     'average_time_ppdtr',...
%     'min_time_ppdtr',...
%     'max_time_ppdtr',...  
%     'average_time_cp',...
%     'min_time_cp',...
%     'max_time_cp',...     
%     'average_iter_ppdtr',...
%     'min_iter_ppdtr',...
%     'max_iter_ppdtr',...  
%     'average_iter_cp',...
%     'min_iter_cp',...
%     'max_iter_cp',...
%     'sigma_set'          
% };
% 
% save('plot_data_compare_sigma.mat', save_vars{:});
%% --- 绘图数据 ---
x_axis = 0.01:0.01:0.1; 

% 计算误差棒 (上误差=Max-Mean, 下误差=Mean-Min)
err_i_cp_high = max_iter_cp - average_iter_cp;
err_i_cp_low  = average_iter_cp - min_iter_cp;

err_t_cp_high = max_time_cp - average_time_cp;
err_t_cp_low  = average_time_cp - min_time_cp;

err_i_ppdtr_high = max_iter_ppdtr - average_iter_ppdtr;
err_i_ppdtr_low  = average_iter_ppdtr - min_iter_ppdtr;

err_t_ppdtr_high = max_time_ppdtr - average_time_ppdtr;
err_t_ppdtr_low  = average_time_ppdtr - min_time_ppdtr;

%% --- 图1：迭代次数对比 (Iteration Count) ---
figure('Color', 'w', 'Position', [100, 100, 600, 450]);
hold on; box on; % grid on;



% 2. 绘制 CP (绿色)
errorbar(x_axis, average_iter_cp, err_i_cp_low, err_i_cp_high, ...
    '-.d', 'Color', [0.25, 0.70, 0.25], ...
    'LineWidth', 1.5, 'MarkerSize', 4, ...
    'MarkerFaceColor', 'w', 'CapSize', 8, ...
    'DisplayName', 'CP');
% 1. 绘制 PPDTR (紫色)
errorbar(x_axis, average_iter_ppdtr, err_i_ppdtr_low, err_i_ppdtr_high, ...
    '--p', 'Color', [0.55, 0.2, 0.55], ...
    'LineWidth', 1.5, 'MarkerSize', 4, ...
    'MarkerFaceColor', 'w', 'CapSize', 8, ...
    'DisplayName', 'PPDTR');
% 3. 美化
xlabel('$\sigma$', 'Interpreter', 'latex', 'FontSize', 14); % 统一用 Sigma 符号
ylabel('Maximum,minimum and average iterations', 'FontSize', 14);
legend( 'PDA','PPDTR', 'Location', 'best', 'FontSize', 12, 'Box', 'on');

% --- 关键修改：设置 X 轴显示具体的 0.01 间隔 ---
set(gca, 'XTick', 0.01:0.01:0.1, ... % 强制显示 0.01, 0.02...
         'XTickLabel', num2str((0.01:0.01:0.1)', '%.2f'), ... % 格式化为两位小数
         'FontSize', 11, 'GridAlpha', 0.3);
xlim([0.005, 0.105]); % 稍微留点边距，防止边缘的点被切掉
hold off;

%% --- 图2：CPU时间对比 (CPU Time) ---
figure('Color', 'w', 'Position', [750, 100, 600, 450]);
hold on; box on; %grid on;



% 2. 绘制 CP
errorbar(x_axis, average_time_cp, err_t_cp_low, err_t_cp_high, ...
    '-.d', 'Color', [0.25, 0.70, 0.25], ...
    'LineWidth', 1.5, 'MarkerSize', 4, ...
    'MarkerFaceColor', 'w', 'CapSize', 8, ...
    'DisplayName', 'CP');
% 1. 绘制 PPDTR
errorbar(x_axis, average_time_ppdtr, err_t_ppdtr_low, err_t_ppdtr_high, ...
    '--p', 'Color', [0.55, 0.2, 0.55], ...
    'LineWidth', 1.5, 'MarkerSize', 4, ...
    'MarkerFaceColor', 'w', 'CapSize', 8, ...
    'DisplayName', 'PPDTR');

% 3. 美化
xlabel('$\sigma$', 'Interpreter', 'latex', 'FontSize', 14);
ylabel('Maximum, minimum and average CPU time (s)', 'FontSize', 14);
legend('PDA', 'PPDTR', 'Location', 'best', 'FontSize', 12, 'Box', 'on');

% --- 关键修改：设置 X 轴显示具体的 0.01 间隔 ---
set(gca, 'XTick', 0.01:0.01:0.1, ...
         'XTickLabel', num2str((0.01:0.01:0.1)', '%.2f'), ...
         'FontSize', 11, 'GridAlpha', 0.3);
xlim([0.005, 0.105]); 
hold off;