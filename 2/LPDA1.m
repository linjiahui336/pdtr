
%% LPDA1算法
function [x,y,obj,iter_k,iiter_x,cputimes,dis,distar] = LPDA1(x0,y0,fun,grad,opts,mo,iter_max)

x = x0;
y = y0;

lambda = opts.lambda;
tau = opts.tau_lpda1;
sigma = opts.sigma_lpda1;
obj = zeros(iter_max,1);
cputimes = zeros(iter_max,1);
dis = zeros(iter_max,1);
distar = zeros(iter_max,1);
cputimes(1) = 0;
obj(1) = (fun(x) + lambda*norm(x,1)-mo)/mo;
dis(1)=1;
iter_k = 1;
iiter_x = 0;
distar(1)=1;
 
%% 迭代求解
while iter_k <= iter_max && obj(iter_k) > opts.tol
    tic;
   
   x_old = x;   
   g_xk = grad(x) + lambda*y;
   x = x - tau*g_xk;
   xm = 2*x - x_old;
 
    %%计算y^{k+1}
    y_old = y;
    ym = y+ sigma*lambda*xm;
    ynorm = max(1,abs(ym));
    y = ym./ynorm;

    iter_k = iter_k + 1;
    %%记录 CPU 时间
    elapsedTime = toc;
    obj(iter_k) = (fun(x) + lambda*norm(x,1) - mo)/mo;
    cputimes(iter_k) = cputimes(iter_k - 1) + elapsedTime;
    ud = [x-x_old;y-y_old];
    uds = [x-opts.xstar;y-opts.ystar];
    dis(iter_k) = ud'*ud;
    distar(iter_k) = uds'*uds;
end
end