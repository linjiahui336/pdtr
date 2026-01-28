%% 信赖域算法求解一般的鞍点问题
   %\min\max f(x) + y^TAx - g(y)
clc;
clear all;
 
load('cp_results.mat');
%load("Experiment_table_Results.mat");
x_star = xcp(end);
y_star = ycp(end);





%% 1. 实验设置
% dimensiony = [100, 500, 800, 1000, 1000, 1200, 1500, 2000];
% dimensionx = [300, 300, 500, 600, 900, 1200, 1200, 1800];
% num_dims = length(dimensionx);
num_dims = 10;
num_trials = 10; % 每个维度测试15次
max_iter = 2000; 

% 算法列表
algo_names = { 'CP', 'BPDA', 'PDAL','PDTR', 'PPDTR'};

%% 2. 初始化数据存储结构体
for name = algo_names
    alg = name{1};
    % 原始数据 (维度 x Trial)
    Results.(alg).raw_iter      = zeros(num_dims, num_trials);
    Results.(alg).raw_time      = zeros(num_dims, num_trials); 
    Results.(alg).raw_iter_x    = zeros(num_dims, num_trials);
    Results.(alg).raw_iter_y    = zeros(num_dims, num_trials);
    Results.(alg).raw_error     = zeros(num_dims, num_trials);
    
    % 平均数据 (维度 x 1)
    Results.(alg).avg_iter      = zeros(num_dims, 1);
    Results.(alg).avg_time      = zeros(num_dims, 1);
    Results.(alg).avg_iter_x    = zeros(num_dims, 1);
    Results.(alg).avg_iter_y    = zeros(num_dims, 1);
    Results.(alg).avg_error     = zeros(num_dims, 1);
end

%% 3. 主循环
for i = 1:num_dims
    N = i*37; 
    M = i*37; 
    fprintf('=== 测试维度 %d/%d: N=%d, M=%d ===\n', i, num_dims, N, M);
     M1 = 200; % 样本数量
    Ainer1 = randn(M1,N); % 随机生成的矩阵 A
    M2 = 200; % 样本数量
    Ainer2 = randn(M2, M);   
 [Lf,f,gradf,hessf] = fFunction(N,M1,Ainer1); %f(x) 的函数值，梯度，海瑟阵
 [Lg,g,gradg,hessg] = gFunction(M,M2,Ainer2); %g(y) 的函数值，梯度，海瑟阵
    % [Lf, f, gradf, hessf] = fFunction(N); 
    % [Lg, g, gradg, hessg] = gFunction(M); 
    
    for trial = 1:num_trials
        if mod(trial, 5) == 0 || trial == 1
            fprintf('   Trial %d/%d...\n', trial, num_trials);
        end
        
        rng(trial + 17 + i*100); 
        
        A = triu(randn(M, N));
        x = 0.2 * ones(N, 1);
        y = 0.2 * ones(M, 1);
        
        opts.theta =-0.5;
        opts.rho = 1.99; opts.eta1 = 1.35; opts.eta2 = 2.5; 
        opts.Deltax = 10; opts.Deltay = 10; opts.c = 0.9;
        opts.Lf = Lf; opts.Lg = Lg; opts.L = norm(A, 2);
        opts.TOLx = 1e-6; opts.TOLy = 1e-6;
        opts.N = N; opts.M = M; opts.alpha0 = 0.95; opts.eta0 = 0.95;
        
        density = 0.3;
        B = sprand(M+N, M+N, density);
        B = (B + B')/2;
        B = B + 50 * speye(M+N);
        opts.W = B; 
        opts.Win = inv(full(opts.W)); 
        
        normA2 = norm(A'*A);
       
        tau_bpda = 0.03; sigma_bpda = 0.99 / (tau_bpda * normA2);
        tau_pdal = 0.02;
        tau_cp = 0.06; sigma_cp = 0.99 / (tau_cp * normA2);
      
        x_dummy = zeros(N, 1);
        y_dummy = zeros(M, 1);
        pre_run_iter = 4000;
        % 2. 跑 CP 算法 4000 步
        x0=x;y0=y;
        [xcp_traj, ycp_traj, ~] = CP(x0, y0, tau_cp, sigma_cp, A, opts, pre_run_iter, x_dummy, y_dummy);
            x_star = xcp_traj;
            y_star = ycp_traj;
      

    
        
        
        %% --- 运行 5 种算法 ---
        
        % 1. PDTR
        [~,~,gn,times,iter,ix,iy,~,~] = pdtr(x,y,A,opts,max_iter,x_star,y_star);
        % 直接赋值，不用函数调用
        Results.PDTR.raw_iter(i, trial)   = iter;
        Results.PDTR.raw_time(i, trial)   = times(iter); 
        Results.PDTR.raw_iter_x(i, trial) = ix;
        Results.PDTR.raw_iter_y(i, trial) = iy;
        Results.PDTR.raw_error(i, trial)  = gn(iter);
        
        % 2. CP
        [~,~,gn,times,iter,ix,iy,~,~] = CP(x,y,tau_cp,sigma_cp,A,opts,max_iter,x_star,y_star);
        Results.CP.raw_iter(i, trial)   = iter;
        Results.CP.raw_time(i, trial)   = times(iter); 
        Results.CP.raw_iter_x(i, trial) = ix;
        Results.CP.raw_iter_y(i, trial) = iy;
        Results.CP.raw_error(i, trial)  = gn(iter);
        
        % 3. PPDTR
        [~,~,gn,times,iter,ix,iy,~,~] = ppdtr(x,y,A,opts,sigma_cp,max_iter,x_star,y_star);
        Results.PPDTR.raw_iter(i, trial)   = iter;
        Results.PPDTR.raw_time(i, trial)   = times(iter); 
        Results.PPDTR.raw_iter_x(i, trial) = ix;
        Results.PPDTR.raw_iter_y(i, trial) = iy;
        Results.PPDTR.raw_error(i, trial)  = gn(iter);

        % 4. BPDA
        [~,~,gn,times,iter,ix,iy,~,~] = BPDA(x,y,tau_bpda,sigma_bpda,A,opts,max_iter,x_star,y_star);
        Results.BPDA.raw_iter(i, trial)   = iter;
        Results.BPDA.raw_time(i, trial)   = times(iter); 
        Results.BPDA.raw_iter_x(i, trial) = ix;
        Results.BPDA.raw_iter_y(i, trial) = iy;
        Results.BPDA.raw_error(i, trial)  = gn(iter);

        % 5. PDAL
        [~,~,gn,times,iter,ix,iy,~,~] = PDAL(x,y,tau_pdal,A,opts,max_iter,x_star,y_star);
        Results.PDAL.raw_iter(i, trial)   = iter;
        Results.PDAL.raw_time(i, trial)   = times(iter); 
        Results.PDAL.raw_iter_x(i, trial) = ix;
        Results.PDAL.raw_iter_y(i, trial) = iy;
        Results.PDAL.raw_error(i, trial)  = gn(iter);
    end
    
    %% 4. 计算当前维度的平均值
    for name = algo_names
        alg = name{1};
        Results.(alg).avg_iter(i)   = mean(Results.(alg).raw_iter(i, :));
        Results.(alg).avg_time(i)   = mean(Results.(alg).raw_time(i, :));
        Results.(alg).avg_iter_x(i) = mean(Results.(alg).raw_iter_x(i, :));
        Results.(alg).avg_iter_y(i) = mean(Results.(alg).raw_iter_y(i, :));
        Results.(alg).avg_error(i)  = mean(Results.(alg).raw_error(i, :));
    end
end
save('Experiment_table_Results.mat', 'Results');

%% 绘图
%% 5. 计算每个算法在各维度下的最大/最小迭代时间、迭代次数
for name = algo_names
    alg = name{1};
    % 迭代时间：最大、最小 (维度 x 1)
    Results.(alg).max_time = zeros(num_dims, 1);
    Results.(alg).min_time = zeros(num_dims, 1);
    % 迭代次数：最大、最小 (维度 x 1)
    Results.(alg).max_iter = zeros(num_dims, 1);
    Results.(alg).min_iter = zeros(num_dims, 1);
    
    for i = 1:num_dims
        % 计算当前维度下15次试验的最大/最小
        Results.(alg).max_time(i) = max(Results.(alg).raw_time(i, :));
        Results.(alg).min_time(i) = min(Results.(alg).raw_time(i, :));
        Results.(alg).max_iter(i) = max(Results.(alg).raw_iter(i, :));
        Results.(alg).min_iter(i) = min(Results.(alg).raw_iter(i, :));
    end
end
load('Experiment_table_Results.mat');

%% 6. 定义绘图样式
% plot_color = {
%     [0.85, 0.25, 0.15],  % 1: PDTR 橙红
%     [0.1, 0.7, 0.2],     % 2: CP    墨绿
%     [0.55, 0.2, 0.55],   % 3: PPDTR 紫褐
%     [0.2, 0.5, 0.7],     % 4: BPDA  湖蓝
%     [0.7, 0.5, 0.2]      % 5: PDAL  暖橙
% };
% plot_color ={[0.85, 0.33, 0.10]; % PDTR (红 - 主角)
%     [0.47, 0.67, 0.19]; % CP (绿)
%     [0.49, 0.18, 0.56]; % PPDTR (紫)
%     [0.00, 0.45, 0.74]; % BPDA (蓝)
%     [0.93, 0.69, 0.13]  % PDAL (金黄)
%     };
plot_color = {
    [0.25, 0.70, 0.25],     % 2: CP    墨绿  
    [0.00, 0.55, 0.90],     % 4: BPDA  湖蓝
    [0.92, 0.65, 0.10],      % 5: PDAL  暖橙
   [0.85, 0.25, 0.15],  % 1: PDTR 橙红
     [0.55, 0.2, 0.55]   % 3: PPDTR 紫褐
    
};
plot_linestyle = { ':', '--', '-.','-', '--'};  % 所有算法实线（可按需改）
plot_marker = {'s', 'd', '^', 'v', 'p'};     % 严格对齐：PDTR(s)、CP(d)、PPDTR(^)、BPDA(v)、PDAL(p)
plot_markersize = {4, 4, 4, 4, 4};

%% 7. 图1：迭代时间（横坐标1-8 + 去网格 + 图例黑框）
figure('Color', 'w', 'Position', [100, 100, 600, 450]);

hold on; box on;

% set(gca, ...
%     'GridLineStyle', 'none', ...  % 去网格
%     'GridAlpha', 0, ...
%     'FontSize', 11, ...
%     'Box', 'on', ...              % 显示图表边框
%     'BoxStyle', 'full', ...       % 边框覆盖整个坐标轴
%     'Color', 'white', ...         % 坐标轴背景白
%     'XColor', 'k', ...            % x轴轴线黑色
%     'YColor', 'k');               % y轴轴线黑色
%生成横坐标1-8
dim_idx = 1:num_dims;

for idx = 1:length(algo_names)
    alg = algo_names{idx};
    color = plot_color{idx};
    linestyle = plot_linestyle{idx};
    marker = plot_marker{idx};
    markersize = plot_markersize{idx};
    
    % 1. 画平均值曲线（指定DisplayName，参与图例）
    plot(dim_idx, Results.(alg).avg_time, ...  % 横坐标用1-8
         'LineStyle', linestyle, ...
         'Color', color, ...
         'LineWidth', 1.5, ...
         'Marker', marker, ...
         'MarkerSize', markersize, ...
         'MarkerFaceColor', color, ...
         'DisplayName', alg);  % 仅该曲线参与图例
    
    % 2. 画最大-最小竖线（不参与图例）
    errorbar(dim_idx, Results.(alg).avg_time, ...  % 横坐标用1-8
             Results.(alg).avg_time - Results.(alg).min_time, ...
             Results.(alg).max_time - Results.(alg).avg_time, ...
             'LineStyle', 'none', ...
             'Color', color, ...
             'LineWidth', 1.5, ...
             'CapSize', 5, ...
             'HandleVisibility', 'off');  % 关键：关闭句柄可见性，不生成图例
end

% 图例加黑色框线
legend({'PDA',  'BPDA', 'PDAL','PDTR', 'PPDTR'},'Location', 'northwest', 'FontSize', 12, 'Box', 'on');
xlabel('Dimension Group (i)', 'Interpreter', 'latex','FontSize', 14);  
ylabel('Maximum, minimum and average CPU time (s)', 'FontSize', 14);
set(gca, 'XTick', dim_idx, 'XTickLabel', num2str(dim_idx'));
set(gca, 'FontSize', 11, 'GridAlpha', 0.3);
xlim([0.5, 10.5]); 
hold off;

%% 8. 图2：迭代次数（横坐标1-8 + 去网格 + 图例黑框）
figure('Color', 'w', 'Position', [100, 100, 600, 450]);
hold on; box on;
% 彻底去掉网格

for idx = 1:length(algo_names)
    alg = algo_names{idx};
    color = plot_color{idx};
    linestyle = plot_linestyle{idx};
    marker = plot_marker{idx};
    markersize = plot_markersize{idx};
    
    % 画平均值曲线
    plot(dim_idx, Results.(alg).avg_iter, ...  % 横坐标用1-8
         'LineStyle', linestyle, ...
         'Color', color, ...
         'LineWidth', 1.5, ...
         'Marker', marker, ...
         'MarkerSize', markersize, ...
         'MarkerFaceColor', color, ...
         'DisplayName', alg);
    
    % 画最大-最小竖线
    errorbar(dim_idx, Results.(alg).avg_iter, ...  % 横坐标用1-8
             Results.(alg).avg_iter - Results.(alg).min_iter, ...
             Results.(alg).max_iter - Results.(alg).avg_iter, ...
             'LineStyle', 'none', ...
             'Color', color, ...
             'LineWidth', 1.5, ...
             'CapSize', 5,...
             'HandleVisibility', 'off');
end

% 图例加黑色框线
legend({'PDA',  'BPDA', 'PDAL','PDTR', 'PPDTR'},'Location', 'northwest', 'FontSize', 12, 'EdgeColor', 'k');
xlabel('Dimension Group (i)','Interpreter', 'latex', 'FontSize', 14);  % 横坐标说明改为“维度索引”
ylabel('Maximum, minimum and average iterations', 'FontSize', 14);
% 强制横坐标显示1-8
set(gca, 'XTick', dim_idx, 'XTickLabel', num2str(dim_idx'));
set(gca, 'FontSize', 11, 'GridAlpha', 0.3);
hold off;
