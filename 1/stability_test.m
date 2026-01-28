clc;
clear all;

load('cp_results.mat');
%load('Algorithm_Plot_Data.mat');
x_star = xcp(end);
y_star = ycp(end);
opts.theta =-0.5;

dimensiony = [800,1000,1000,1200,1500,2000];
dimensionx = [500,600,900,1200,1200,1800];

num_trials = 10; %每个维度的测试次数

% average_iter_pdtr = zeros(size(dimensionx));
% max_iter_pdtr = zeros(size(dimensionx));
% min_iter_pdtr = zeros(size(dimensionx));
% average_time_pdtr = zeros(size(dimensionx));
% max_time_pdtr = zeros(size(dimensionx));
% min_time_pdtr = zeros(size(dimensionx));
% 
% average_iter_ppdtr = zeros(size(dimensionx));
% max_iter_ppdtr = zeros(size(dimensionx));
% min_iter_ppdtr = zeros(size(dimensionx));
% average_time_ppdtr = zeros(size(dimensionx));
% max_time_ppdtr = zeros(size(dimensionx));
% min_time_ppdtr = zeros(size(dimensionx));
% 
% average_iter_cp = zeros(size(dimensionx));
% max_iter_cp = zeros(size(dimensionx));
% min_iter_cp = zeros(size(dimensionx));
% average_time_cp = zeros(size(dimensionx));
% max_time_cp = zeros(size(dimensionx));
% min_time_cp = zeros(size(dimensionx));

average_iter_pdal = zeros(size(dimensionx));
max_iter_pdal = zeros(size(dimensionx));
min_iter_pdal = zeros(size(dimensionx));
average_time_pdal = zeros(size(dimensionx));
max_time_pdal = zeros(size(dimensionx));
min_time_pdal = zeros(size(dimensionx));
average_iiter_pdal = zeros(size(dimensionx));
average_error_pdal = zeros(size(dimensionx));
average_disk_pdal = zeros(size(dimensionx));

average_iter_bpda = zeros(size(dimensionx));
max_iter_bpda = zeros(size(dimensionx));
min_iter_bpda = zeros(size(dimensionx));
average_time_bpda = zeros(size(dimensionx));
max_time_bpda = zeros(size(dimensionx));
min_time_bpda = zeros(size(dimensionx));
average_iiter_bpda = zeros(size(dimensionx));
average_error_bpda = zeros(size(dimensionx));
average_disk_bpda = zeros(size(dimensionx));

 for i=1:length(dimensionx) 
  N = dimensionx(i); %变量x的维度
  M = dimensiony(i); %变量y的维度

  % iter_counts_pdtr = zeros(1, num_trials);
  % times_pdtr = zeros(1, num_trials);
  % 
  % iter_counts_ppdtr = zeros(1, num_trials);
  % times_ppdtr = zeros(1, num_trials);
  % 
  % iter_counts_cp = zeros(1, num_trials);
  % times_cp = zeros(1, num_trials);

  iter_counts_bpda = zeros(1, num_trials);
  times_bpda = zeros(1, num_trials);
  iiter_counts_bpda = zeros(1, num_trials);
  error_bpda = zeros(1, num_trials);
  distar_bpda = zeros(1, num_trials);
  disk_bpda = zeros(1, num_trials);

  iter_counts_pdal = zeros(1, num_trials);
  times_pdal = zeros(1, num_trials);
  iiter_counts_pdal = zeros(1, num_trials); 
  error_pdal = zeros(1, num_trials);
  distar_pdal = zeros(1, num_trials);
  disk_pdal = zeros(1, num_trials);

   for trial = 1:num_trials
        rng(trial+2);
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
   opts.c = 0.9;
 opts.alpha0 = 0.95;
  opts.eta0 =0.95;
  %% 矫正矩阵W
% %稀疏矩阵
 density = 0.3; % 稀疏度
 B = sprand(M+N, M+N, density);% 创建一个稀疏随机矩阵
 B = (B + B')/2 ;% 确保矩阵是对称的
 B = B + 50* speye(M+N);
 isPositiveDefinite = all(eig(full(B)) > 0);% 检查正定性
 opts.W=B; % 应该输出 true
 opts.Win = inv(opts.W);

  tau = 0.06;sigmma = 0.99/(tau*norm(A'*A));
  [xpdatr,ypdtr,grad_norm_pdtr,cputimes_pdtr,iter_k_pdtr,iiter_x_pdtr,iiter_y_pdtr,dis_pdtr,dis1_pdtr] = pdtr(x,y,A,opts,2000,x_star,y_star);
 % [xcp,ycp,grad_norm_cp,cputimes_cp,iter_k_cp,iiter_x_cp,iiter_y_cp,dis_cp,dis1_cp] = CP(x,y,tau,sigmma,A,opts,2000,x_star,y_star);
 % [xppdtr,yppdtr,grad_norm_ppdtr,cputimes_ppdtr,iter_k_ppdtr,iiter_x_ppdtr,iiter_y_ppdtr,dis_ppdtr,dis1_ppdtr] = ppdtr(x,y,A,opts,sigmma,2000,x_star,y_star);
 % tau0 = 0.03;sigma0 = 0.99/(tau0*norm(A'*A));
 % [xbpda,ybpda,grad_norm_bpda,cputimes_bpda,iter_k_bpda,iiter_x_bpda,iiter_y_bpda,dis_bpda,dis1_bpda] = BPDA(x,y,tau0,sigma0,A,opts,2000,x_star,y_star);
 % tau0=0.02;
 % [xpdal,ypdal,grad_norm_pdal,cputimes_pdal,iter_k_pdal,iiter_x_pdal,iiter_y_pdal,dis_pdal,dis1_pdal] = PDAL(x,y,tau0,A,opts,2000,x_star,y_star);


% iter_counts_pdtr(trial) = iter_k_pdtr;
% times_pdtr(trial) = cputimes_pdtr(iter_k_pdtr);
% 
% iter_counts_ppdtr(trial) = iter_k_ppdtr;
% times_ppdtr(trial) = cputimes_ppdtr(iter_k_ppdtr);
% 
% iter_counts_cp(trial) = iter_k_cp;
% times_cp(trial) = cputimes_cp(iter_k_cp);

iter_counts_bpda(trial) = iter_k_bpda;
times_bpda(trial) = cputimes_bpda(iter_k_bpda);
iiter_counts_bpda(trial) = mean(iiter_x_bpda,iiter_y_bpda);
error_bpda(trial) = grad_norm_bpda(iter_k_bpda);
distar_bpda(trial) = dis_bpda(iter_k_bpda);
disk_bpda(trial) = dis1_bpda(iter_k_bpda);

iter_counts_pdal(trial) = iter_k_pdal;
times_pdal(trial) = cputimes_pdal(iter_k_pdal);
iiter_counts_pdal(trial) = mean(iiter_x_pdal,iiter_y_pdal);
error_pdal(trial) = grad_norm_pdal(iter_k_pdal);
distar_pdal(trial) = dis_pdal(iter_k_pdal);
disk_pdal(trial) = dis1_pdal(iter_k_pdal);
   end
% average_iter_pdtr(i) = mean(iter_counts_pdtr);
% max_iter_pdtr(i) = max(iter_counts_pdtr);
% min_iter_pdtr(i) = min(iter_counts_pdtr);
% average_time_pdtr(i) = mean(times_pdtr);
% max_time_pdtr(i) = max(times_pdtr);
% min_time_pdtr(i) = min(times_pdtr);
% 
% average_iter_ppdtr(i) = mean(iter_counts_ppdtr);
% max_iter_ppdtr(i) = max(iter_counts_ppdtr);
% min_iter_ppdtr(i) = min(iter_counts_ppdtr);
% average_time_ppdtr(i) = mean(times_ppdtr);
% max_time_ppdtr(i) = max(times_ppdtr);
% min_time_ppdtr(i) = min(times_ppdtr);
% 
% average_iter_cp(i) = mean(iter_counts_cp);
% max_iter_cp(i) = max(iter_counts_cp);
% min_iter_cp(i) = min(iter_counts_cp);
% average_time_cp(i) = mean(times_cp);
% max_time_cp(i) = max(times_cp);
% min_time_cp(i) = min(times_cp);

average_iter_bpda(i) = mean(iter_counts_bpda);
max_iter_bpda(i) = max(iter_counts_bpda);
min_iter_bpda(i) = min(iter_counts_bpda);
average_time_bpda(i) = mean(times_bpda);
max_time_bpda(i) = max(times_bpda);
min_time_bpda(i) = min(times_bpda);
average_iiter_bpda(i) = mean(iiter_counts_bpda) ;
average_error_bpda(i) = mean(error_bpda);
average_disk_bpda(i) = mean(disk_bpda);

average_iter_pdal(i) = mean(iter_counts_pdal);
max_iter_pdal(i) = max(iter_counts_pdal);
min_iter_pdal(i) = min(iter_counts_pdal);
average_time_pdal(i) = mean(times_pdal);
max_time_pdal(i) = max(times_pdal);
min_time_pdal(i) = min(times_pdal);
average_iiter_pdal(i) = mean(iiter_counts_pdal);
average_error_pdal(i) = mean(error_pdal);
average_disk_pdal(i) = mean(disk_pdal);
 end
%% 存数据
save_vars = {
    'dimensionx',          % x轴维度组索引
    'average_iter_pdtr',   % PDTR平均迭代次数
    'max_iter_pdtr',       % PDTR最大迭代次数
    'min_iter_pdtr',       % PDTR最小迭代次数
    'average_iter_ppdtr',  % PPDTR平均迭代次数
    'max_iter_ppdtr',      % PPDTR最大迭代次数
    'min_iter_ppdtr',      % PPDTR最小迭代次数
    'average_iter_cp',     % CP平均迭代次数
    'max_iter_cp',         % CP最大迭代次数
    'min_iter_cp',         % CP最小迭代次数
    'average_iter_bpda',     % BPDA平均迭代次数
    'max_iter_bpda',         % BPDA最大迭代次数
    'min_iter_bpda',         % BPDA最小迭代次数
    'average_iter_pdal',     % PDAL平均迭代次数
    'max_iter_pdal',         % PDAL最大迭代次数
    'min_iter_pdal',         % PDAL最小迭代次数
    'average_time_pdtr',   % PDTR平均时间
    'max_time_pdtr',       % PDTR最大时间
    'min_time_pdtr',       % PDTR最小时间
    'average_time_ppdtr',  % PPDTR平均时间
    'max_time_ppdtr',      % PPDTR最大时间
    'min_time_ppdtr',      % PPDTR最小时间
    'average_time_cp',     % CP平均时间
    'max_time_cp',         % CP最大时间
    'min_time_cp',          % CP最小时间
    'average_time_bpda',     % BPDA平均时间
    'max_time_bpda',         % BPDA最大时间
    'min_time_bpda'          % BPDA最小时间
    'average_time_pdal',     % PDAL平均时间
    'max_time_pdal',         % PDAL最大时间
    'min_time_pdal',          % PDAL最小时间
   'average_iiter_pdal',  %内迭代
   'average_error_pdal',  %误差
   'average_error_bpda',  %误差
   'average_iiter_bpda'

};

save('Algorithm_Plot_Data.mat', save_vars{:}); 

%load('Algorithm_Plot_Data.mat');

%%
figure('Color','white','Position',[100 100 800 600]); 
i = 1:length(dimensionx);

% -------------------- 核心参数配置 --------------------
line_width_avg = 2;       
marker_size_avg = 3;      
error_line_width = 2.5;   
error_cap_size = 10;      
y_tick_interval = 200;    

% -------------------- 1. PDTR算法 --------------------
err_iter_lower_pdtr = average_iter_pdtr - min_iter_pdtr;
err_iter_upper_pdtr = max_iter_pdtr - average_iter_pdtr;
h1 = plot(i, average_iter_pdtr, '-o', ...
         'Color', [1, 0, 0], 'LineWidth', line_width_avg, ...
         'MarkerSize', marker_size_avg, 'MarkerFaceColor', [1,0,0]);
hold on;
errorbar(i, average_iter_pdtr, err_iter_lower_pdtr, err_iter_upper_pdtr, ...
         'Color', [1,0,0], 'LineStyle', 'none', ...
         'CapSize', error_cap_size, 'LineWidth', error_line_width);

% -------------------- 2. PPDTR算法 --------------------
err_iter_lower_ppdtr = average_iter_ppdtr - min_iter_ppdtr;
err_iter_upper_ppdtr = max_iter_ppdtr - average_iter_ppdtr;
h2 = plot(i, average_iter_ppdtr, '-d', ...
         'Color', [0.5, 0, 0.8], 'LineWidth', line_width_avg, ...
         'MarkerSize', marker_size_avg, 'MarkerFaceColor', [0.5,0,0.8]);
errorbar(i, average_iter_ppdtr, err_iter_lower_ppdtr, err_iter_upper_ppdtr, ...
         'Color', [0.5,0,0.8], 'LineStyle', 'none', ...
         'CapSize', error_cap_size, 'LineWidth', error_line_width);

% -------------------- 3. CP算法 --------------------
err_iter_lower_cp = average_iter_cp - min_iter_cp;
err_iter_upper_cp = max_iter_cp - average_iter_cp;
h3 = plot(i, average_iter_cp, '-s', ...
         'Color', [0, 0.7, 0], 'LineWidth', line_width_avg, ...
         'MarkerSize', marker_size_avg, 'MarkerFaceColor', [0,0.7,0]);
errorbar(i, average_iter_cp, err_iter_lower_cp, err_iter_upper_cp, ...
         'Color', [0,0.7,0], 'LineStyle', 'none', ...
         'CapSize', error_cap_size, 'LineWidth', error_line_width);
% -------------------- 3. BPDA算法 --------------------
err_iter_lower_bpda = average_iter_bpda - min_iter_bpda;
err_iter_upper_bpda = max_iter_bpda - average_iter_bpda;
h31 = plot(i, average_iter_bpda, '-^', ...
         'Color', [0.00, 0.55, 0.90], 'LineWidth', line_width_avg, ...
         'MarkerSize', marker_size_avg, 'MarkerFaceColor', [0.00, 0.55, 0.90]);
errorbar(i, average_iter_bpda, err_iter_lower_bpda, err_iter_upper_bpda, ...
         'Color', [0.00, 0.55, 0.90], 'LineStyle', 'none', ...
         'CapSize', error_cap_size, 'LineWidth', error_line_width);
% -------------------- 3. PDAL算法 --------------------
err_iter_lower_pdal = average_iter_pdal - min_iter_pdal;
err_iter_upper_pdal = max_iter_pdal - average_iter_pdal;
h32 = plot(i, average_iter_pdal, '-p', ...
         'Color', [0.92, 0.65, 0.10], 'LineWidth', line_width_avg, ...
         'MarkerSize', marker_size_avg, 'MarkerFaceColor', [0.92, 0.65, 0.10]);
errorbar(i, average_iter_pdal, err_iter_lower_pdal, err_iter_upper_pdal, ...
         'Color', [0.92, 0.65, 0.10], 'LineStyle', 'none', ...
         'CapSize', error_cap_size, 'LineWidth', error_line_width);
% -------------------- Y轴优化（整数刻度） --------------------
y_min_all = min([min_iter_pdtr, min_iter_ppdtr, min_iter_cp]);
y_max_all = max([max_iter_pdtr, max_iter_ppdtr, max_iter_cp]);
y_lim_min = max(0, y_min_all - 0.01*y_max_all);
y_lim_max = y_max_all + 0.01*y_max_all;

y_ticks = linspace(y_lim_min, y_lim_max, 8);
y_ticks = round(y_ticks); % 刻度取整为整数

set(gca, ...
    'XTick', 1:6, ...
    'YTick', y_ticks, ...       
    'YLim', [y_lim_min, y_lim_max], ...              
    'FontSize', 12, ...
    'GridLineStyle', ':', ...                        
    'GridAlpha', 0.5, ...                            
    'Box', 'on');                                    


xlabel('Dimension Group (1-6)', 'FontSize', 14, 'FontWeight', 'bold');
ylabel('Maximum,minimum and average iterations', 'FontSize', 14, 'FontWeight', 'bold');
legend([h1,h2,h3,h31,h32], {'PDTR','PPDTR','PDA','BPDA','PDAL'}, ...
       'Location', 'northeast', 'FontSize', 12, ...
       'EdgeColor', 'k'); % 'k'代表黑色框线


hold off;
%load('Algorithm_Plot_Data.mat');
%%
% ========== 绘图2：CPU时间（平均值连线 + 最大/最小误差棒） ==========
figure('Color','white','Position',[750 100 800 600]); % 放大画布
i = 1:length(dimensionx);

% -------------------- 核心参数配置（统一控制样式） --------------------
line_width_avg = 2;       % 平均值线条宽度（加粗）
marker_size_avg = 3;      % 平均值标记大小（缩小）
error_line_width = 2.5;   % 误差棒竖线宽度（大幅加粗）
error_cap_size = 10;      % 误差棒顶端横线长度（加宽）

% -------------------- 1. PDTR算法 --------------------
err_time_lower_pdtr = average_time_pdtr - min_time_pdtr;
err_time_upper_pdtr = max_time_pdtr - average_time_pdtr;
% 平均值：高饱和红色+细标记+粗线条+标记填充色
h4 = plot(i, average_time_pdtr, '-o', ...
         'Color', [1, 0, 0], 'LineWidth', line_width_avg, ...
         'MarkerSize', marker_size_avg, 'MarkerFaceColor', [1,0,0]);
hold on;
% 最大/最小（误差棒：超粗竖线+宽顶端横线）
errorbar(i, average_time_pdtr, err_time_lower_pdtr, err_time_upper_pdtr, ...
         'Color', [1,0,0], 'LineStyle', 'none', ...
         'CapSize', error_cap_size, 'LineWidth', error_line_width);

% -------------------- 2. PPDTR算法 --------------------
err_time_lower_ppdtr = average_time_ppdtr - min_time_ppdtr;
err_time_upper_ppdtr = max_time_ppdtr - average_time_ppdtr;
% 平均值：高饱和紫色+细标记+粗线条+标记填充色
h5 = plot(i, average_time_ppdtr, '-d', ...
         'Color', [0.5, 0, 0.8], 'LineWidth', line_width_avg, ...
         'MarkerSize', marker_size_avg, 'MarkerFaceColor', [0.5,0,0.8]);
% 最大/最小（误差棒：超粗竖线+宽顶端横线）
errorbar(i, average_time_ppdtr, err_time_lower_ppdtr, err_time_upper_ppdtr, ...
         'Color', [0.5,0,0.8], 'LineStyle', 'none', ...
         'CapSize', error_cap_size, 'LineWidth', error_line_width);

% -------------------- 3. CP算法 --------------------
err_time_lower_cp = average_time_cp - min_time_cp;
err_time_upper_cp = max_time_cp - average_time_cp;
% 平均值：高饱和绿色+细标记+粗线条+标记填充色
h6 = plot(i, average_time_cp, '-s', ...
         'Color', [0, 0.7, 0], 'LineWidth', line_width_avg, ...
         'MarkerSize', marker_size_avg, 'MarkerFaceColor', [0,0.7,0]);
% 最大/最小（误差棒：超粗竖线+宽顶端横线）
errorbar(i, average_time_cp, err_time_lower_cp, err_time_upper_cp, ...
         'Color', [0,0.7,0], 'LineStyle', 'none', ...
         'CapSize', error_cap_size, 'LineWidth', error_line_width);
% -------------------- 3. BPDA算法 --------------------
err_time_lower_bpda = average_time_bpda - min_time_bpda;
err_time_upper_bpda = max_time_bpda - average_time_bpda;
% 平均值：高饱和绿色+细标记+粗线条+标记填充色
h7 = plot(i, average_time_bpda, '-s', ...
         'Color', [0.00, 0.55, 0.90], 'LineWidth', line_width_avg, ...
         'MarkerSize', marker_size_avg, 'MarkerFaceColor', [0.00, 0.55, 0.90]);
% 最大/最小（误差棒：超粗竖线+宽顶端横线）
errorbar(i, average_time_bpda, err_time_lower_bpda, err_time_upper_bpda, ...
         'Color', [0.00, 0.55, 0.90], 'LineStyle', 'none', ...
         'CapSize', error_cap_size, 'LineWidth', error_line_width);
% -------------------- 3. PDAL算法 --------------------
err_time_lower_pdal = average_time_pdal - min_time_pdal;
err_time_upper_pdal = max_time_pdal - average_time_pdal;
% 平均值：高饱和绿色+细标记+粗线条+标记填充色
h8 = plot(i, average_time_pdal, '-s', ...
         'Color', [0.92, 0.65, 0.10], 'LineWidth', line_width_avg, ...
         'MarkerSize', marker_size_avg, 'MarkerFaceColor', [0.92, 0.65, 0.10]);
% 最大/最小（误差棒：超粗竖线+宽顶端横线）
errorbar(i, average_time_pdal, err_time_lower_pdal, err_time_upper_pdal, ...
         'Color', [0.92, 0.65, 0.10], 'LineStyle', 'none', ...
         'CapSize', error_cap_size, 'LineWidth', error_line_width);

% -------------------- Y轴优化（整数刻度+精准范围） --------------------
% 自动计算Y轴范围（覆盖所有数据，上下留10%余量）
y_min_all = min([min_time_pdtr, min_time_ppdtr, min_time_cp]);
y_max_all = max([max_time_pdtr, max_time_ppdtr, max_time_cp]);
y_lim_min = max(0, y_min_all - 0.01*y_max_all);
y_lim_max = y_max_all + 0.01*y_max_all;

% 生成整数刻度（避免小数）
y_ticks = linspace(y_lim_min, y_lim_max, 8);
y_ticks = round(y_ticks); % 刻度取整为整数

set(gca, ...
    'XTick', 1:6, ...
    'YTick', y_ticks, ...       % 整数刻度，数量精简
    'YLim', [y_lim_min, y_lim_max], ...  % 精准范围，压缩空白
    'FontSize', 12, ...
    'GridLineStyle', ':', ...    % 虚线网格，不干扰视觉
    'GridAlpha', 0.5, ...        % 网格半透明
    'Box', 'on');                % 保留边框

% -------------------- 图形美化 --------------------
xlabel('Dimension Group (1-6)', 'FontSize',14, 'FontWeight','bold');
ylabel('Maximum,minimum and average CPU time (s)', 'FontSize',14, 'FontWeight','bold');
legend([h4,h5,h6,h7,h8], {'PDTR','PPDTR','PDA','BPDA','PDAL'}, ...
       'Location','northeast', 'FontSize',12, ...
       'EdgeColor', 'k'); % 黑色框线

hold off;
