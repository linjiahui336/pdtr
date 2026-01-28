%% CP算法
function [x,y,grad_norm,cputimes,iter_k,dis,dis1] = LPDA2(x,y,tau,sigmma,A,opts,iter_max,x_star,y_star)

[~,~,gradf,~] = fFunction(opts.N,opts.M1,opts.Ainer1); % f(x) 的函数值，梯度，海瑟阵
[~,~,gradg,~] = gFunction(opts.M,opts.M2,opts.Ainer2); % g(y) 的函数值，梯度，海瑟阵
 % merit function
 grad = @(x,y) norm(gradf(x)+ A'*y,2)^2 + norm(gradg(y)-A*x,2)^2;
 %dis = @(x,y) norm(x-opts.xend,2)^2 + norm(y-opts.yend,2)^2;
 %保存merit function values
 grad_norm = zeros(iter_max,1);
 %dis_norm =zeros(iter_max,1);
 cputimes = zeros(iter_max,1);
 dis = zeros(iter_max,1);
 dis1 = zeros(iter_max,1);
 iter_k = 1;
 grad_norm(1)=grad(x,y);
 %dis_norm(1)=dis(x,y);
 cputimes(1)=0;
  dis1(1)=1;
  Win = opts.Win;
 udiff = [x-x_star;y-y_star];
 dis(1)=udiff'*Win*udiff;
%% 迭代求解
while iter_k <= iter_max && cputimes(iter_k)<30  %&& grad_norm(iter_k) > 1e-5 %dis1(iter_k) > 1e-9 
    tic;
   
   x_old = x;
   g_xk = gradf(x) + A'*y;
   x = x - tau*g_xk;
   
   xm = 2*x-x_old;
   
   y_old = y;
   g_yk = gradg(y) - A*xm;
   y = y - sigmma*g_yk;

   iter_k = iter_k + 1;
                                 

     % 记录 CPU 时间
    elapsedTime = toc;
    cputimes(iter_k) = cputimes(iter_k - 1) + elapsedTime;
    grad_norm(iter_k) = grad(x,y);
    udiff1 = [x-x_old;y-y_old];
    udiff = [x-x_star;y-y_star];
    dis(iter_k) = udiff'*Win*udiff;
    dis1(iter_k) = udiff1'*udiff1;
    %dis_norm(iter_k) =dis(x,y);
    
end
cputimes = cputimes(1:iter_k);

dis = dis(1:iter_k);
 
  end