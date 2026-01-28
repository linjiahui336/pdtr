%% This program applies the primal-dual trust region method to 
%%%% solve the L1 logistic regression model and compare with the performance of the primal-dual alogrithm
%%%% \min f(x) + \lambda \|x\|_1, f(x)=\sum_{i=1}^m \log(1+ \exp(-b_i a_i^Tx)) 
%%%% \min \max f(x) + \lambda y^Tx - delta_{\infinity}(y)

%% 在不同的数据集上进行实验。导入 LIBSVM 数据集 a9a 上的实验，|libsvmread| 为另外运行的读入程序。
%dataset = 'rcv1_train.binary';
clc;
clear all;
% dataset ='real-sim';
% [b,A] = libsvmread(dataset);
% [m,n] = size(A);
%% 在 CINA 数据集上的实验。
dataset = 'rcv1_train.binary';
[b,A] = libsvmread(dataset);
[m,n] = size(A);
%lambda = 1e-2/m;
 load('rcv1_train_star.mat');
 opts.xstar = x_pda;
 opts.ystar = y_pda;
% opts.xstar = zeros(n,1);
% opts.ystar = zeros(n,1);
%% 在ijcnn1 数据集上的实验。
% dataset = 'kdda.t';
% [b,A] = libsvmread(dataset);
% [m,n] = size(A);
% lambda = 1e-2/m;

rng(17);
fun = @(x) lr_loss(A,b,x);
grad = @(x) grad_lr(A,b,x);
hess = @(x,u) hess_lr(A,b,x,u);

x0 = randn(n,1);
y0 = randn(n,1);

opts.lambda = 0.005*norm(A'*b,inf);
% num = 1000;
% Iter_k_pda = zeros(num,1);
% Iiter_pda = zeros(num,1);
% Cputimes_pda = zeros(num,1);
% Dis_pda = zeros(num,1);

% Iter_k_pdtr = zeros(num,1);
% Iiter_pdtr = zeros(num,1);
% Cputimes_pdtr = zeros(num,1);
% Dis_pdtr = zeros(num,1);
% 
% Iter_k_bpda = zeros(num,1);
% Iiter_bpda = zeros(num,1);
% Cputimes_bpda = zeros(num,1);
% Dis_bpda = zeros(num,1);
% 
% Iter_k_pdal = zeros(num,1);
% Iiter_pdal = zeros(num,1);
% Cputimes_pdal = zeros(num,1);
% Dis_pdal = zeros(num,1);
%for i = 1:1
%opts.tau_pdtr = 0.03*i;
%opts.tau_pdtr = 0.04;
%opts.sigma_pdtr = 0.99/(opts.tau_pdtr*opts.lambda^2);
% opts.tau_pda = 0.01*i;
% opts.sigma_pda = 0.99/(opts.tau_pda*opts.lambda^2);
% opts.tau = 0.01*i;

K = b.*A;
%opts.sigma_pdtr = 15;
sigmax=svds(K,1);
opts.Lf = 0.25*sigmax^2;
%opts.Lf = 0.25*norm(full(A),2)^2;
opts.Delta = 10;
opts.rho = 1.99; %矫正步步长的松弛参数
opts.eta1 = 1.35; %调整信赖域半径的参数
opts.eta2 = 2.5; %调整信赖域半径的参数
opts.c = 0; % \|H^k_x - \nabla^2 f(x^k)\| <= c 海瑟阵的近似误差
%opts.W = eye(2*n);
% % %稀疏矩阵
%  density = 0.3; % 稀疏度
% % % 创建一个稀疏随机矩阵
%  B = sprand(2*n,2*n, density);
% % % 确保矩阵是对称的
%  B = (B + B')/2 ;
% % % 确保矩阵是正定的
% % % 可以通过加上 n*I 来确保正定性
%  B = B + 50* speye(2*n);
% %B = B + 10*eye(M+N);
% % %B = B + 10* eye(M+N);
% % 检查正定性
% isPositiveDefinite = all(eig(full(B)) > 0);
% 
 opts.W=1; % 应该输出 true
 opts.c = 0.9;
 opts.alpha0 = 0.95;
 opts.eta0 =0.95;
 opts.tol = 1e-3; %-3
 mo = fun(opts.xstar)+opts.lambda*norm(opts.xstar,1);
%% 用PDTR算一个最优解
 %[obj,~,~] = PDTR(x0,y0,fun,grad,hess,opts,100000);
%% 调用算法
 %mo = 1.832312146626103e+04;
%  %mo = 4.378480152016848e+03;
iter_max = 20000000;
  %  opts.tau_pda = 0.03;opts.sigma_pda = 0.99/(opts.tau_pda*opts.lambda^2);
  %  [x_pda,y_pda,obj_pda,iter_k_pda,iiter_pda,cputimes_pda,dis_pda,distar_pda] = PDA(x0,y0,fun,grad,opts,mo,iter_max);
  %  opts.tau_pdtr = 0.06;opts.sigma_pdtr = 0.99/(opts.tau_pdtr*opts.lambda^2);
  % [obj_pdtr,iter_k_pdtr,iiter_pdtr,cputimes_pdtr,dis_pdtr,distar_pdtr] = PDTR(x0,y0,fun,grad,hess,opts,mo,iter_max);
 % opts.tau_bpda = 0.03;opts.sigma_bpda = 0.99/(opts.tau_bpda*opts.lambda^2);
 % [obj_bpda,iter_k_bpda,iiter_bpda,cputimes_bpda,dis_bpda,distar_bpda] = BPDA(x0,y0,fun,grad,opts,mo,iter_max);
 % opts.tau_pdal = 0.02;opts.sigma_pdal = 0.99/(opts.tau_pdal*opts.lambda^2);
 % [obj_pdal,iter_k_pdal,iiter_pdal,cputimes_pdal,dis_pdal,distar_pdal] = PDAL(x0,y0,fun,grad,opts,mo,iter_max);
 %opts.tau_lpda1 = 0.00008;opts.sigma_lpda1 = ((1/opts.tau_lpda1)-opts.Lf)/opts.lambda^2;
 opts.sigma_lpda1 = 0.008;opts.tau_lpda1 = 1/(opts.Lf + opts.sigma_lpda1*opts.lambda^2);
 [x,y,obj,iter_k,iiter_x,cputimes,dis,distar] = LPDA1(x0,y0,fun,grad,opts,mo,iter_max);
% m1 = min(obj_pda); sigma_1 = 0.08;   tau_1 = 1/(opts.Lf + sigma_1*norm(A'*A));
% m2 = min(obj_pdtr);
% mo = min(m1,m2);
% obj_pda = obj_pda-mo-(m2-m1);
% obj_pdtr = obj_pdtr-mo-(m2-m1);
% index_pdtr = find(dia_pdtr < 1e-5,1);
% index_pda = find(dis_pda < 1e-5, 1);
% index_pdtr = iter_k_pdtr;
% index_pda = iter_k_pda;

% Iter_k_pda(i) = iter_k_pda;
% Iiter_pda (i) = iiter_pda;
% Cputimes_pda(i) = cputimes_pda(iter_k_pda);
% Dis_pda(i) = dis_pda(iter_k_pda);
% 
% Iter_k_pdtr(i) = iter_k_pdtr;
% Iiter_pdtr (i) = iiter_pdtr;
% Cputimes_pdtr(i) = cputimes_pdtr(iter_k_pdtr);
% Dis_pdtr(i) = dis_pdtr(iter_k_pdtr);

% Iter_k_bpda(i) = iter_k_bpda;
% Iiter_bpda (i) = iiter_bpda;
% Cputimes_bpda(i) = cputimes_bpda(iter_k_bpda);
% Dis_bpda(i) = dis_bpda(iter_k_bpda);

% Iter_k_pdal(i) = iter_k_pdal;
% Iiter_pdal (i) = iiter_pdal;
% Cputimes_pdal(i) = cputimes_pdal(iter_k_pdal);
% Dis_pdal(i) = dis_pdal(iter_k_pdal);
%end
%save('w8a_star','x_pda','y_pda');

  %% 画图
%  step = 2;
%  iter_k_pdtr = iter_k_pdtr-1;
% figure(1)
% semilogy(cputimes_pdtr(1:step:iter_k_pdtr),obj_pdtr(1:step:iter_k_pdtr),'-<','Color', [0.9, 0.6, 0.1],'LineWidth',1.5);
% hold on;
% semilogy(cputimes_pda(1:step:iter_k_pda),obj_pda(1:step:iter_k_pda),'-s', 'Color', [0.3, 0.4, 0.8],'LineWidth',1.5);
% %title('ijcnn1.test','FontSize', 14);
% xlabel('CPU time', 'FontSize', 14);
% ylabel('$$F(x^k)-F(x^*)$$','Interpreter', 'latex', 'FontSize', 14);
% legend('PDTR','PDA');hold off;
% 
% figure(2)
% semilogy(cputimes_pdtr(1:step:iter_k_pdtr),distar_pdtr(1:step:iter_k_pdtr),'-<','Color', [0.9, 0.6, 0.1],'LineWidth',1.5);
% hold on;
% semilogy(cputimes_pda(1:step:iter_k_pda),dis_pda(1:step:iter_k_pda),'-s', 'Color', [0.3, 0.4, 0.8],'LineWidth',1.5);
% %title('ijcnn1.test','FontSize', 14);
% xlabel('CPU time', 'FontSize', 14);
% ylabel('$$\|x^{k+1}-x^*\|^2$$','Interpreter', 'latex', 'FontSize', 14);
% legend('PDTR','PDA');hold off;


%% 画图
% step =200;
% figure(1)
% semilogy(1:step:index_pdtr,obj_pdtr(1:step:index_pdtr),'-<','Color', [0.9, 0.6, 0.1],'LineWidth',1.5);
% hold on;
% semilogy(1:step:index_pda,obj_pda(1:step:index_pda),'-s', 'Color', [0.3, 0.4, 0.8],'LineWidth',1.5);
% 
% % 单独绘制 PDTR 的最后一个点
% if mod(index_pdtr-1, step) ~= 0 % 检查最后一个点是否未被绘制
%     semilogy([step * floor((index_pdtr-1) / step) + 1, index_pdtr], ...
%              [obj_pdtr(step * floor((index_pdtr-1) / step) + 1), obj_pdtr(index_pdtr)], ...
%              '-<', 'Color', [0.9, 0.6, 0.1], 'LineWidth', 1.5); % 连线到最后一个点
%     semilogy(index_pdtr, obj_pdtr(index_pdtr), '-<', 'Color', [0.9, 0.6, 0.1],  'LineWidth', 1.5); % 单独标记最后一个点
% end
% % 单独绘制 PDA 的最后一个点
% if mod(index_pda-1, step) ~= 0 % 检查最后一个点是否未被绘制
%     semilogy([step * floor((index_pda-1) / step) + 1, index_pda], ...
%              [obj_pda(step * floor((index_pda-1) / step) + 1), obj_pda(index_pda)], ...
%              '-s', 'Color', [0.3, 0.4, 0.8], 'LineWidth', 1.5); % 连线到最后一个点
%     semilogy(index_pda, obj_pda(index_pda), '-s', 'Color', [0.3, 0.4, 0.8],  'LineWidth', 1.5); % 单独标记最后一个点
% end
% %title('a9a','FontSize', 14);
% xlabel('Iterations', 'FontSize', 14);
% ylabel('$$f(x^k)-f(x^*)$$','Interpreter', 'latex', 'FontSize', 14);
% legend('PDTR','PDA');hold off;
% 
% 
% figure(2)
% semilogy(cputimes_pdtr(1:step:index_pdtr),obj_pdtr(1:step:index_pdtr),'-<','Color', [0.9, 0.6, 0.1],'LineWidth',1.5);
% hold on;
% semilogy(cputimes_pda(1:step:index_pda),obj_pda(1:step:index_pda),'-s', 'Color', [0.3, 0.4, 0.8],'LineWidth',1.5);
% % 如果最后一个点未被绘制，则单独添加最后一个点并连线
% if mod(index_pdtr-1, step) ~= 0
%     % 获取最后一个被绘制的点的索引
%     last_index_pdtr = step * floor((index_pdtr-1) / step) + 1;
%     % 连线到最后一个点
%     semilogy([cputimes_pdtr(last_index_pdtr), cputimes_pdtr(index_pdtr)], ...
%              [obj_pdtr(last_index_pdtr), obj_pdtr(index_pdtr)], ...
%              '-<', 'Color', [0.9, 0.6, 0.1], 'LineWidth', 1.5);
%     % 单独标记最后一个点
%     semilogy(cputimes_pdtr(index_pdtr), obj_pdtr(index_pdtr), '-<', 'Color', [0.9, 0.6, 0.1],  'LineWidth', 1.5);
% end
% % 如果最后一个点未被绘制，则单独添加最后一个点并连线
% if mod(index_pda-1, step) ~= 0
%     % 获取最后一个被绘制的点的索引
%     last_index_pda = step * floor((index_pda-1) / step) + 1;
%     % 连线到最后一个点
%     semilogy([cputimes_pda(last_index_pda), cputimes_pda(index_pda)], ...
%              [obj_pda(last_index_pda), obj_pda(index_pda)], ...
%              '-s', 'Color', [0.3, 0.4, 0.8], 'LineWidth', 1.5);
%     % 单独标记最后一个点
%     semilogy(cputimes_pda(index_pda), obj_pda(index_pda), '-s', 'Color', [0.3, 0.4, 0.8],  'LineWidth', 1.5);
% end
% %title('a9a','FontSize', 14);
% xlabel('CPU time', 'FontSize', 14);
% ylabel('$$f(x^k)-f(x^*)$$','Interpreter', 'latex', 'FontSize', 14);
% legend('PDTR','PDA');hold off;
%% 辅助函数
% % 逻辑回归问题的目标函数
% function f = lr_loss(A,b,x)
% Ax = A*x;
% expba = exp(- b.*Ax);
% f = sum(log(1 + expba));
% end
% function g = grad_lr(A,b,x)
% Ax = A*x;
% Atran = A';
% expba = exp(- b.*Ax);
% g = Atran*(b./(1+expba) - b);
% end
% %%%
% function H = hess_lr(A,b,x,u)
%     Ax = A*x;
%     Atran = A';
%     expba = exp(- b.*Ax);
%     p = 1./(1 + expba);
%     w = p.*(1-p);
%     H = Atran*(w.*(A*u));
% end
%%
% 逻辑回归问题的目标函数
function f = lr_loss(A, b, x)
    z = b .* (A * x);
    f = sum(log(1 + exp(-abs(z))) + max(0, -z));
end

function g = grad_lr(A, b, x)
    z = b .* (A * x);
    p = 1 ./ (1 + exp(z)); 
    g = -A' * (b .* p);
end

%%% Hessian-Vector Product
function H = hess_lr(A, b, x, u)
    % Ax = A * x;
    % z = b .* Ax;
    % p = 1 ./ (1 + exp(-z));
    % w = p .* (1 - p); % 权重向量 (对角阵对角线)
    % Au = A * u;
    % H = A' * (w .* Au);
    Au = A * u;
    H = 0.25 * (A' * Au);
end