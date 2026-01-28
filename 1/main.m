%% 信赖域算法求解一般的鞍点问题
   %\min\max f(x) + y^TAx - g(y)
clc;
%clear all;
 
%load('cp_results.mat');
%load('plot_data_differentalg_cpu.mat')
% x_star = xcp(end);
% y_star = ycp(end);
opts.theta =0;

 %% 存储不同theta的结果
 M=200;
 N=200;
 % theta  = [-1,-0.5,0,0.5,1];
 % grad_theta = cell(1,5);
 % dis_theta = cell(1,5);
 % cpu_theta = cell(1,5);

%% 存储平均的结果
% dimensiony = [100,500,800,1000,1000,1200,1500,2000];
% dimensionx = [300,300,500,600,900,1200,1200,1800];

%num_trials = 1; %每个维度的测试次数
% average_iter_pdtr = zeros(size(dimensionx));
% average_iiter_x_pdtr = zeros(size(dimensionx));
% average_iiter_y_pdtr = zeros(size(dimensionx));
% average_time_pdtr = zeros(size(dimensionx));
% average_error_pdtr = zeros(size(dimensionx));

% average_iter_cp = zeros(size(dimensionx));
% average_iiter_x_cp = zeros(size(dimensionx));
% average_iiter_y_cp = zeros(size(dimensionx));
% average_time_cp = zeros(size(dimensionx));
% average_error_cp = zeros(size(dimensionx));
% 
% average_iter_ppdtr = zeros(size(dimensionx));
% average_iiter_x_ppdtr = zeros(size(dimensionx));
% average_iiter_y_ppdtr= zeros(size(dimensionx));
% average_time_ppdtr = zeros(size(dimensionx));
% average_error_ppdtr = zeros(size(dimensionx));
%% 目标函数以及梯度和海瑟矩阵
  %rng(17);
 % for i=1:length(dimensionx) 
 %  N = dimensionx(i); %变量x的维度
 %  M = dimensiony(i); %变量y的维度

  % iter_counts_pdtr = zeros(1, num_trials);
  % inneriter_counts_x_pdtr = zeros(1, num_trials);
  % inneriter_counts_y_pdtr = zeros(1, num_trials);
  % times_pdtr = zeros(1, num_trials);
  % error_pdtr = zeros(1,num_trials);
  % 
  % iter_counts_cp = zeros(1, num_trials);
  % times_cp = zeros(1, num_trials);
  % inneriter_counts_x_cp = zeros(1, num_trials);
  % inneriter_counts_y_cp = zeros(1, num_trials);
  % error_cp = zeros(1,num_trials);
  % % 
  % iter_counts_ppdtr = zeros(1, num_trials);
  % times_ppdtr = zeros(1, num_trials);
  % inneriter_counts_x_ppdtr = zeros(1, num_trials);
  % inneriter_counts_y_ppdtr = zeros(1, num_trials);
  % error_ppdtr = zeros(1,num_trials);
  % % 
  % iter_counts_bpda = zeros(1, num_trials);
  % times_bpda = zeros(1, num_trials);
  % inneriter_counts_x_bpda = zeros(1, num_trials);
  % inneriter_counts_y_bpda = zeros(1, num_trials);
  % error_bpda = zeros(1,num_trials);
  % %
  % iter_counts_pdal = zeros(1, num_trials);
  % inneriter_counts_x_pdal = zeros(1, num_trials);
  % inneriter_counts_y_pdal = zeros(1, num_trials);
  % times_pdal = zeros(1, num_trials);
  % error_pdal = zeros(1,num_trials);
  % 
   % for trial = 1:10
   %      rng(trial); %yongde7 17 27
   rng(27);
  A = triu(randn(M,N));
  %A = rand(M,N);
% target_cond = 1e6; 
% S_vec = logspace(log10(target_cond), 0, N); 
% 
% A = gallery('randsvd', [M, N], target_cond, 3);
 real_cond = cond(A);
 fprintf('实际条件数: %.2e\n', real_cond);


  %x = 0.01*randn(N,1);
  %y = 0.01*randn(M,1); 
   x = 0.2*ones(N,1);
   y = 0.2*ones(M,1); 
  opts.N=N;
  opts.M = M;
  opts.M1 = 200; % 样本数量
  opts.Ainer1 = randn(opts.M1,opts.N); % 随机生成的矩阵 A
  opts.M2 = 200; % 样本数量
  opts.Ainer2 = randn(opts.M2, opts.M);   

%  S_vec1 = logspace(0, 5, N); 
% S_data1 = diag(S_vec1); 
% [U1, ~] = qr(randn(opts.M1, N), 0); 
% [V1, ~] = qr(randn(N, N), 0);
% opts.Ainer1 = U1 * S_data1 * V1';
% S_vec2 = logspace(0, 5, M);
% S_data2 = diag(S_vec2);
% [U2, ~] = qr(randn(opts.M2, M), 0);
% [V2, ~] = qr(randn(M, M), 0);
% opts.Ainer2 = U2 * S_data2 * V2';

[Lf,f,gradf,hessf] = fFunction(N,opts.M1,opts.Ainer1); %f(x) 的函数值，梯度，海瑟阵
 [Lg,g,gradg,hessg] = gFunction(M,opts.M2,opts.Ainer2); %g(y) 的函数值，梯度，海瑟阵

%% 初始化及参数设置
%for i = 1:num_trials
 % for i=1:length(theta)
 % opts.theta =theta(i);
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
 %% 计算最优解
 kkt_eqn = @(z) deal( ...
    [gradf(z(1:N)) + A'*z(N+1:end);   A*z(1:N) - gradg(z(N+1:end))], ... % F
    [hessf(z(1:N)),  A';              A,       -hessg(z(N+1:end))]   ... % J
);

% 设置 fsolve 使用我们提供的 Jacobian
options = optimoptions('fsolve', 'SpecifyObjectiveGradient', true, ...
                       'Display', 'iter', 'FunctionTolerance', 1e-8);

% 求解
x0=x;
y0=y;tic;
z_opt = fsolve(kkt_eqn, [x0; y0], options);
solve_time = toc;
% 结果
x_opt = z_opt(1:N);
y_opt = z_opt(N+1:end);
disp(['最优解 x 范数: ', num2str(norm(x_opt))]);
fprintf('\n求解完成，耗时: %.4f 秒\n', solve_time);


% % 1. 定义 KKT 残差方程 (目标是让它等于0)
% % z(1:N)是x, z(N+1:end)是y
% kkt_fun = @(z) [ gradf(z(1:N)) + A'*z(N+1:end); 
%                  A*z(1:N) - gradg(z(N+1:end)) ];
% 
% % 2. 设置 lsqnonlin 选项 (LM算法，高精度)
% opts_lm = optimoptions('lsqnonlin', 'Algorithm', 'levenberg-marquardt', ...
%                        'FunctionTolerance', 1e-20, 'StepTolerance', 1e-20, ...
%                        'Display', 'final'); % 仅显示最终结果
% 
% % 3. 求解 (z0 设为全0或其他)
% fprintf('正在计算 Ground Truth...\n');
% z_star = lsqnonlin(kkt_fun, zeros(N+M, 1), [], [], opts_lm);
% 
% % 4. 拆解结果
% x_star = z_star(1:N);
% y_star = z_star(N+1:end);
% 
% % 5. 验证一下精度
% fprintf('Ground Truth 梯度残差: %.2e\n', norm(kkt_fun(z_star)));
%% 比较the primal-dual trust region method 和 CP
        % tau_cp = 0.06; sigma_cp = 0.99 / (tau_cp * norm(A'*A));      
        % x_dummy = zeros(N, 1);
        % y_dummy = zeros(M, 1);
        % pre_run_iter = 4000;
        % % 2. 跑 CP 算法 4000 步
        % x0=x;y0=y;
        % [xcp_traj, ycp_traj, ~] = CP(x0, y0, tau_cp, sigma_cp, A, opts, pre_run_iter, x_dummy, y_dummy);
        %     x_star = xcp_traj;
        %     y_star = ycp_traj;
        % iter_max = 10000;
        % [x_opt,y_opt,~,~,~,~,~,~,~] = pdtr(x,y,A,opts,iter_max,0,0);
    
%%
%load('star.mat');
%load('xystar.mat');

%nn = 0.95*(1/sqrt(norm(A'*A)));
%tau0 = 0.03;sigma0 = 0.99/(tau0*norm(A'*A));

iter_max = 50000;
iter_max_bpda = 600; %x_star = x_opt;y_star=y_opt;
tau_ppdtr = 0.04; sigma_ppdtr = 0.99/(tau_ppdtr*norm(A'*A));
[xpdatr,ypdtr,grad_norm_pdtr,cputimes_pdtr,iter_k_pdtr,iiter_x_pdtr,iiter_y_pdtr,dis_pdtr,dis1_pdtr] = pdtr(x,y,A,opts,iter_max,x_star,y_star);
tau_cp = 0.06; sigma_cp = 0.99/(tau_cp*norm(A'*A));   
[xcp,ycp,grad_norm_cp,cputimes_cp,iter_k_cp,iiter_x_cp,iiter_y_cp,dis_cp,dis1_cp] = CP(x,y,tau_cp,sigma_cp,A,opts,iter_max,x_star,y_star);
[xppdtr,yppdtr,grad_norm_ppdtr,cputimes_ppdtr,iter_k_ppdtr,iiter_x_ppdtr,iiter_y_ppdtr,dis_ppdtr,dis1_ppdtr] = ppdtr(x,y,A,opts,sigma_ppdtr,iter_max,x_star,y_star);
    tau0 = 0.03;sigma0 = 0.99/(tau0*norm(A'*A));
    [xbpda,ybpda,grad_norm_bpda,cputimes_bpda,iter_k_bpda,iiter_x_bpda,iiter_y_bpda,dis_bpda,dis1_bpda] = BPDA(x,y,tau0,sigma0,A,opts,iter_max_bpda,x_star,y_star);
    tau0=0.02;
    [xpdal,ypdal,grad_norm_pdal,cputimes_pdal,iter_k_pdal,iiter_x_pdal,iiter_y_pdal,dis_pdal,dis1_pdal] = PDAL(x,y,tau0,A,opts,iter_max,x_star,y_star);
     % iter_max = 3000000;
     % sigma_2 = 0.08; llsig = norm(A'*A)/((1/sigma_2)-opts.Lg);  tau_2 = 1/(opts.Lf + llsig);
     % [xlpda2,ylpda2,grad_norm_lpda2,cputimes_lpda2,iter_k_lpda2,dis_lpda2,dis1_lpda2] = LPDA2(x,y,tau_2,sigma_2,A,opts,iter_max,x_star,y_star); 
     % 
     % sigma_1 = 0.08;   tau_1 = 1/(opts.Lf + sigma_1*norm(A'*A));
     % [xlpda1,ylpda1,grad_norm_lpda1,cputimes_lpda1,iter_k_lpda1,dis_lpda1,dis1_lpda1] = LPDA1(x,y,tau_1,sigma_1,A,opts,iter_max,x_star,y_star); 
  % end
     % iter_counts_pdtr(trial) = iter_k_pdtr;
% inneriter_counts_x_pdtr(trial) = iiter_x_pdtr;
% inneriter_counts_y_pdtr(trial) = iiter_y_pdtr;
% times_pdtr(trial) = cputimes_pdtr(iter_k_pdtr);
% error_pdtr(trial) = grad_norm_pdtr(iter_k_pdtr);
% 
% 
% iter_counts_cp(trial) = iter_k_cp;
% inneriter_counts_x_cp(trial) = iiter_x_cp;
% inneriter_counts_y_cp(trial) = iiter_y_cp;
% times_cp(trial) = cputimes_cp(iter_k_cp); 
% error_cp(trial) = grad_norm_cp(iter_k_cp);
% % 
% iter_counts_ppdtr(trial) = iter_k_ppdtr;
% inneriter_counts_x_ppdtr(trial) = iiter_x_ppdtr;
% inneriter_counts_y_ppdtr(trial) = iiter_y_ppdtr;
% times_ppdtr(trial) = cputimes_ppdtr(iter_k_ppdtr); 
% error_ppdtr(trial) = grad_norm_ppdtr(iter_k_ppdtr);
% % 
% iter_counts_bpda(trial) = iter_k_bpda;
% inneriter_counts_x_bpda(trial) = iiter_x_bpda;
% inneriter_counts_y_bpda(trial) = iiter_y_bpda;
% times_bpda(trial) = cputimes_bpda(iter_k_bpda); 
% error_bpda(trial) = grad_norm_bpda(iter_k_bpda);
% % 
% iter_counts_pdal(trial) = iter_k_pdal;
% inneriter_counts_x_pdal(trial) = iiter_x_pdal;
% inneriter_counts_y_pdal(trial) = iiter_y_pdal;
% times_pdal(trial) = cputimes_pdal(iter_k_pdal); 
% error_pdal(trial) = grad_norm_pdal(iter_k_pdal);
%% 测试不同的theta
% grad_theta{i} = grad_norm_pdtr(1:iter_k_pdtr);
% dis_theta{i} = dis_pdtr(1:iter_k_pdtr);
% cpu_theta{i} = cputimes_pdtr(1:iter_k_pdtr);
% 
%  end
%计算平均的迭代次数和时间
%%
% average_iter_pdtr = mean(iter_counts_pdtr);
% average_iiter_x_pdtr = mean(inneriter_counts_x_pdtr);
% average_iiter_y_pdtr = mean(inneriter_counts_y_pdtr);
% average_time_pdtr = mean(times_pdtr);
% average_error_pdtr = mean(error_pdtr);
% average_iter_pdtr(i) = mean(iter_counts_pdtr);
% average_iiter_x_pdtr(i) = mean(inneriter_counts_x_pdtr);
% average_iiter_y_pdtr(i) = mean(inneriter_counts_y_pdtr);
% average_time_pdtr(i) = mean(times_pdtr);
% average_error_pdtr(i) = mean(error_pdtr);
% average_iter_cp = mean(iter_counts_cp);
% average_iiter_x_cp = mean(inneriter_counts_x_cp);
% average_iiter_y_cp = mean(inneriter_counts_y_cp);
% average_time_cp = mean(times_cp);
% average_error_cp = mean(error_cp);
% 
% average_iter_bpda = mean(iter_counts_bpda);
% average_iiter_x_bpda = mean(inneriter_counts_x_bpda);
% average_iiter_y_bpda = mean(inneriter_counts_y_bpda);
% average_time_bpda = mean(times_bpda);
% average_error_bpda= mean(error_bpda);

% average_iter_cp(i) = mean(iter_counts_cp);
% average_iiter_x_cp(i) = mean(inneriter_counts_x_cp);
% average_iiter_y_cp(i) = mean(inneriter_counts_y_cp);
% average_time_cp(i) = mean(times_cp);
% average_error_cp(i) = mean(error_cp);
% 
% average_iter_ppdtr = mean(iter_counts_ppdtr);
% average_iiter_x_ppdtr = mean(inneriter_counts_x_ppdtr);
% average_iiter_y_ppdtr = mean(inneriter_counts_y_ppdtr);
% average_time_ppdtr = mean(times_ppdtr);
% average_error_ppdtr = mean(error_ppdtr);

% average_iter_ppdtr(i) = mean(iter_counts_ppdtr);
% average_iiter_x_ppdtr(i) = mean(inneriter_counts_x_ppdtr);
% average_iiter_y_ppdtr(i) = mean(inneriter_counts_y_ppdtr);
% average_time_ppdtr(i) = mean(times_ppdtr);
% average_error_ppdtr(i) = mean(error_ppdtr);

% average_iter_pdal = mean(iter_counts_pdal);
% average_iiter_x_pdal = mean(inneriter_counts_x_pdal);
% average_iiter_y_pdal = mean(inneriter_counts_y_pdal);
% average_time_pdal = mean(times_pdal);
% average_error_pdal = mean(error_pdal);

  %end
%  average_iiter_cp = 0.5*(average_iiter_x_cp + average_iiter_y_cp);
%  average_iiter_pdtr = 0.5*(average_iiter_x_pdtr + average_iiter_y_pdtr);
%  average_iiter_ppdtr = 0.5*(average_iiter_x_ppdtr + average_iiter_y_ppdtr);
 %% 画图-6组数据的比较
% %度量函数随迭代次数的变化
%    figure(1)
%       semilogy(1:10:iter_k_pdtr,grad_norm_pdtr(1:10:iter_k_pdtr),'-<','Color', [0.9, 0.6, 0.1],'LineWidth',1.5);
%       hold on
%       semilogy(1:10:iter_k_cp,grad_norm_cp(1:10:iter_k_cp),'-s', 'Color', [0.3, 0.4, 0.8],'LineWidth',1.5);
%       xlabel('Iterations', 'FontSize', 14);
%       ylabel('$$\|F(u^k)\|^2$$', 'Interpreter', 'latex','FontSize', 14);
%       legend('PDTR','PDA');hold off
%度量函数随CPU时间的变化
% step = 15;
%    figure(2)
%       semilogy(cputimes_pdtr(1:step:iter_k_pdtr),grad_norm_pdtr(1:step:iter_k_pdtr),'-*','Color', [0.9, 0.3, 0.1],'LineWidth',1.0);
%       hold on
%       semilogy(cputimes_ppdtr(1:step:iter_k_ppdtr),grad_norm_ppdtr(1:step:iter_k_ppdtr),'-*','Color', [0.5, 0.2, 0.6],'LineWidth',1.0);
%       hold on
%       semilogy(cputimes_cp(1:step:iter_k_cp),grad_norm_cp(1:step:iter_k_cp),'-*', 'Color', [0.6, 0.7, 0.2],'LineWidth',1.0);
% 
%       xlabel('CPU time', 'FontSize', 14);
%       ylabel('$$\|F(u^k)\|^2$$', 'Interpreter', 'latex', 'FontSize', 14);
%       legend('PDTR','PPDTR','PDA');hold off
% 
%       iter_k_pdtr = find(dis_pdtr < 5e-10,1);
%       iter_k_cp = find(dis_cp < 5e-10,1);
%       iter_k_ppdtr = find(dis_ppdtr < 5e-10,1);
%% 变化趋势-梯度范数-五种算法比较
step =50;
figure(2)
semilogy(cputimes_cp(1:step:iter_k_cp), grad_norm_cp(1:step:iter_k_cp), '-s', 'Color', [0.25, 0.70, 0.25], 'LineWidth', 1.8, 'MarkerSize', 4);
hold on
  semilogy(cputimes_bpda(1:step:iter_k_bpda), grad_norm_bpda(1:step:iter_k_bpda), '-^', 'Color', [0.00, 0.55, 0.90], 'LineWidth', 1.8, 'MarkerSize', 4);
  semilogy(cputimes_pdal(1:25:iter_k_pdal), grad_norm_pdal(1:25:iter_k_pdal), '-p', 'Color', [0.92, 0.65, 0.10], 'LineWidth', 1.8, 'MarkerSize', 4);
 semilogy(cputimes_pdtr(1:step:iter_k_pdtr), grad_norm_pdtr(1:step:iter_k_pdtr), '-<', 'Color', [0.85, 0.25, 0.15], 'LineWidth', 1.8, 'MarkerSize', 4);
 semilogy(cputimes_ppdtr(1:step:iter_k_ppdtr), grad_norm_ppdtr(1:step:iter_k_ppdtr), '-d', 'Color', [0.55, 0.2, 0.55], 'LineWidth', 1.8, 'MarkerSize', 4); 

 %semilogy(cputimes_lpda2(1:step:iter_k_lpda2), grad_norm_lpda2(1:step:iter_k_lpda2), '-d', 'Color', [0.9, 0.4, 0.3], 'LineWidth', 1.8, 'MarkerSize', 4);
 %semilogy(cputimes_lpda1(1:step:iter_k_lpda1), grad_norm_lpda1(1:step:iter_k_lpda1), '-d', 'Color', [0.7, 0.4, 0.7], 'LineWidth', 1.8, 'MarkerSize', 4);
 xlabel('CPU time', 'FontSize', 14);
ylabel('$\|F(u^k)\|^2$', 'Interpreter', 'latex', 'FontSize', 14, 'FontWeight', 'bold');
legend( 'PDA','BPDA','PDAL','PDTR', 'PPDTR','LPDA2','LPDA1','Location', 'best', 'FontSize', 12);

%title('Algorithm Performance', 'FontSize', 16, 'FontWeight', 'bold');
% x_min = min([cputimes_pdtr(:); cputimes_ppdtr(:); cputimes_cp(:); cputimes_bpda(:); cputimes_pdal(:)]);
% x_max = max([cputimes_pdtr(:); cputimes_ppdtr(:); cputimes_cp(:); cputimes_bpda(:);cputimes_pdal(:)]);
% y_min = min([grad_norm_pdtr(:); grad_norm_ppdtr(:); grad_norm_cp(:); grad_norm_bpda(:); grad_norm_pdal(:)]);
% y_max = max([grad_norm_pdtr(:); grad_norm_ppdtr(:); grad_norm_cp(:); grad_norm_bpda(:),; grad_norm_pdal(:)]);
% set(gca, 'XLim', [x_min, x_max], 'YLim', [1.5*y_min, 3*y_max]);
% ylim([1e-5,1e5]);
% xlim([0, 1.2]);
% ylim([1e-15,15000]);
hold off

%% 变化趋势-最优点之间-五种算法比较
figure(3)
semilogy(cputimes_cp(1:step:iter_k_cp), dis_cp(1:step:iter_k_cp), '-s', 'Color', [0.25, 0.70, 0.25], 'LineWidth', 1.8, 'MarkerSize', 4);
hold on
 semilogy(cputimes_bpda(1:step:iter_k_bpda), dis_bpda(1:step:iter_k_bpda), '-^', 'Color', [0.00, 0.55, 0.90], 'LineWidth', 1.8, 'MarkerSize', 4);
 semilogy(cputimes_pdal(1:20:iter_k_pdal), dis_pdal(1:20:iter_k_pdal), '-p', 'Color', [0.92, 0.65, 0.10], 'LineWidth', 1.8, 'MarkerSize', 4);
semilogy(cputimes_pdtr(1:step:iter_k_pdtr), dis_pdtr(1:step:iter_k_pdtr), '-<', 'Color', [0.85, 0.25, 0.15], 'LineWidth', 1.8, 'MarkerSize', 4);
semilogy(cputimes_ppdtr(1:step:iter_k_ppdtr), dis_ppdtr(1:step:iter_k_ppdtr), '-d', 'Color', [0.55, 0.2, 0.55], 'LineWidth', 1.8, 'MarkerSize', 4);
% step =50;
 %semilogy(cputimes_lpda2(1:step:iter_k_lpda2), dis_lpda2(1:step:iter_k_lpda2), '-d', 'Color', [0.9, 0.4, 0.3], 'LineWidth', 1.8, 'MarkerSize', 4);
 %semilogy(cputimes_lpda1(1:step:end), dis_lpda1(1:step:end), '-d', 'Color', [0.7, 0.4, 0.7], 'LineWidth', 1.8, 'MarkerSize', 4);
%grid on
xlabel('CPU time', 'FontSize', 14);
ylabel('$\|u^{k}-u^*\|^2_{W^{-1}}$', 'Interpreter', 'latex', 'FontSize', 14, 'FontWeight', 'bold');
legend( 'PDA','BPDA','PDAL','PDTR', 'PPDTR', 'Location', 'best', 'FontSize', 12);
hold off
%  xlim([0, 1.2]); 
% ylim([1e-20,1]);

%% === 自动提取各精度阶段的性能指标 ===

% 1. 定义想要查询的精度阈值
target_thresholds = [1e-3, 1e-6, 1e-9, 1e-12];

% 2. 将所有算法的数据整理到一个结构体数组中，方便循环处理
Algorithms = struct();

% --- PDA (CP) ---
Algorithms(1).name = 'PDA';
Algorithms(1).time = cputimes_cp(1:iter_k_cp);
Algorithms(1).dis  = dis_cp(1:iter_k_cp);

% --- PDTR ---
Algorithms(2).name = 'PDTR';
Algorithms(2).time = cputimes_pdtr(1:iter_k_pdtr);
Algorithms(2).dis  = dis_pdtr(1:iter_k_pdtr);

% --- PPDTR ---
Algorithms(3).name = 'PPDTR';
Algorithms(3).time = cputimes_ppdtr(1:iter_k_ppdtr);
Algorithms(3).dis  = dis_ppdtr(1:iter_k_ppdtr);

% --- LPDA2 ---
Algorithms(4).name = 'LPDA2';
Algorithms(4).time = cputimes_lpda2(1:iter_k_lpda2);
Algorithms(4).dis  = dis_lpda2(1:iter_k_lpda2);

% --- LPDA1 (注意处理一下长度，防止没有 iter_k_lpda1 变量) ---
if exist('iter_k_lpda1', 'var')
    len_lpda1 = iter_k_lpda1;
else
    len_lpda1 = length(dis_lpda1); % 兜底
end
Algorithms(5).name = 'LPDA1';
Algorithms(5).time = cputimes_lpda1(1:len_lpda1);
Algorithms(5).dis  = dis_lpda1(1:len_lpda1);

% 3. 循环计算并打印表格
fprintf('\n========================================================================================\n');
fprintf('算法性能统计表 (阈值: 1e-3, 1e-6, 1e-9, 1e-12)\n');
fprintf('========================================================================================\n');
fprintf('%-8s | %-10s | %-12s | %-10s | %-15s\n', '算法', '目标精度', '耗时(s)', '迭代步数', '实际达到精度');
fprintf('----------------------------------------------------------------------------------------\n');

% 用于保存结果矩阵 (算法数 x 阈值数 x 指标3) [可选，便于后续调用]
ResultData = zeros(length(Algorithms), length(target_thresholds), 3); 

for i = 1:length(Algorithms)
    algo_name = Algorithms(i).name;
    time_vec  = Algorithms(i).time;
    dis_vec   = Algorithms(i).dis;
    
    for j = 1:length(target_thresholds)
        thresh = target_thresholds(j);
        
        % 核心逻辑：找到第一个小于等于阈值的索引
        idx = find(dis_vec <= thresh, 1);
        
        if ~isempty(idx)
            % 找到了
            curr_time = time_vec(idx);
            curr_iter = idx;
            curr_dis  = dis_vec(idx);
            
            % 打印一行
            fprintf('%-8s | 1e%-9d | %-12.4f | %-10d | %-15.4e\n', ...
                algo_name, log10(thresh), curr_time, curr_iter, curr_dis);
            
            % 保存数据 (Time, Iter, Precision)
            ResultData(i, j, :) = [curr_time, curr_iter, curr_dis];
        else
            % 没达到该精度 (比如停在了 1e-5)
            fprintf('%-8s | 1e%-9d | %-12s | %-10s | %-15s\n', ...
                algo_name, log10(thresh), '-', '-', '未达到');
            ResultData(i, j, :) = [NaN, NaN, NaN];
        end
    end
    fprintf('----------------------------------------------------------------------------------------\n');
end

%% 可选：生成 LaTeX 表格格式 (方便直接复制到论文)
fprintf('\n=== LaTeX 表格代码片段 (Time / Iter) ===\n');
fprintf('Algorithm & 1e-3 & 1e-6 & 1e-9 & 1e-12 \\\\ \\hline\n');
for i = 1:length(Algorithms)
    fprintf('%-8s', Algorithms(i).name);
    for j = 1:length(target_thresholds)
        val_time = ResultData(i, j, 1);
        if isnan(val_time)
            fprintf(' & - ');
        else
            % 格式：时间(秒)
            fprintf(' & %.2fs', val_time); 
        end
    end
    fprintf(' \\\\\n');
end
%% 保存不同算法cpu对比的数据
% save_vars = {
%     'step', 'iter_k_pdtr', 'iter_k_ppdtr', 'iter_k_cp', 'iter_k_bpda','iter_k_pdal', ...
%     'cputimes_pdtr', 'cputimes_ppdtr', 'cputimes_cp', 'cputimes_bpda', 'cputimes_pdal',...
%     'grad_norm_pdtr', 'grad_norm_ppdtr', 'grad_norm_cp', 'grad_norm_bpda','grad_norm_pdal', ...
%     'dis_pdtr', 'dis_ppdtr', 'dis_cp', 'dis_bpda', 'dis_pdal'
% };
% save('plot_data_differentalg_cpu.mat', save_vars{:});
%%

   % figure(3)
   %    semilogy(cputimes_pdtr(1:step:iter_k_pdtr),dis_pdtr(1:step:iter_k_pdtr),'-<','Color', [0.9, 0.3, 0.1],'LineWidth',1.0);
   %    hold on
   %    semilogy(cputimes_ppdtr(1:step:iter_k_ppdtr),dis_ppdtr(1:step:iter_k_ppdtr),'-d','Color', [0.5, 0.2, 0.6],'LineWidth',1.0);
   %    hold on
   %    semilogy(cputimes_cp(1:step:iter_k_cp),dis_cp(1:step:iter_k_cp),'-s', 'Color', [0.6, 0.7, 0.2],'LineWidth',1.0);
   % 
   %    xlabel('CPU time','FontSize', 14);
   %    ylabel('$$\|u^{k+1}-u^k\|^2_{W^{-1}}$$', 'Interpreter', 'latex','FontSize', 14);
   %    legend('PDTR','PPDTR','PDA');hold off\
 %%

%% 画图——不同的theta效果
%存数据-读数据
%save('PDTR_param_plot_data.mat', 'cpu_theta', 'grad_theta', 'dis_theta', 'theta');

% my_colors = [
%   0.85, 0.25, 0.15;  
%     0.30, 0.70, 0.30;  
%     0.20, 0.55, 0.90;  
%     0.90, 0.65, 0.10; 
%     0.55, 0.20, 0.55 
% ];
% %load('PDTR_param_plot_data.mat')
% % 线型和标记定义
% mk_styles = {'o', 's', 'd', '^', 'v'}; % 标记
% ln_styles = {'-', '-', '-', '-', '-'}; % 线型：全实线（删掉你原有的点划线，极致整洁） % 建议全用实线，靠颜色和标记区分即可，看起来更整洁
% plot_markersize = {5, 5, 5, 5, 5};
% 
% 
% % --- 第一张图：残差范数 (Residual Norm) ---
% plot_performance(cpu_theta, grad_theta, theta, my_colors, mk_styles, ln_styles, ...
%     'CPU time ', '$$\|F(u^k)\|^2$$', [0, 0.25], 10);
% 
% % --- 第二张图：距离最优解 (Distance to Optimality) ---
% plot_performance(cpu_theta, dis_theta, theta, my_colors, mk_styles, ln_styles, ...
%     'CPU time ', '$$\|u^{k}-u^*\|^2_{W^{-1}}$$', [0, 0.25], 20);
% 
% %%3. 封装的绘图函数 (放在脚本末尾)
% function plot_performance(x_data, y_data, theta_vals, colors, markers, lines, x_lbl, y_lbl, x_limit, step_size)
% figure;
%     %figure('Color', 'w', 'Position', [100, 100, 600, 450]); % 设置白色背景和尺寸
%     hold on; box on; %grid on;
% 
%     for i = 1:length(theta_vals)
%         % 循环取色，防止 theta 数量超过颜色数量
%         c_idx = mod(i-1, size(colors, 1)) + 1;
%         m_idx = mod(i-1, length(markers)) + 1;
%         l_idx = mod(i-1, length(lines)) + 1;
% 
%         % 提取数据
%         X = x_data{i};
%         Y = y_data{i};
% 
%         if length(X) > step_size
%             mk_indices = 1:step_size:length(X);
%         else
%             mk_indices = 1:length(X);
%         end
% 
%         semilogy(X, Y, ...
%             'Color', colors(c_idx, :), ...
%             'LineStyle', lines{l_idx}, ...
%             'LineWidth', 1.8, ...       % 线条稍微加粗
%             'Marker', markers{m_idx}, ...
%             'MarkerIndices', mk_indices, ... % 关键：控制标记密度
%             'MarkerSize', 5, ...
%             'MarkerFaceColor', 'w', ... % 标记填充白色，增加层次感
%             'DisplayName', ['\theta = ', num2str(theta_vals(i))]);
%     end
% 
%     % 坐标轴美化
%     xlabel(x_lbl, 'FontSize', 14);
%     ylabel(y_lbl, 'Interpreter', 'latex', 'FontSize', 14, 'FontWeight', 'bold');
% 
%     set(gca, 'YScale', 'log');
%     %xlim(x_limit);
% xlim([0,1.2]);
%     % 网格样式
%     %set(gca, 'GridLineStyle', ':', 'GridAlpha', 0.5, 'LineWidth', 1);
% 
%     % 图例
%     legend('Location', 'best', 'FontSize', 12);
% 
%     hold off;
% end
%%
