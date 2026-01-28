function [obj,iter_k,iiter_x,cputimes,dis,distar] = PDAL(x0,y0,fun,grad,opts,mo,iter_max)
x = x0;
y = y0;

lambda = opts.lambda;
tau = opts.tau_pdal;
sigma = opts.sigma_pdal;
Lf = opts.Lf;
obj = zeros(iter_max,1);
cputimes = zeros(iter_max,1);
dis = zeros(iter_max,1);
distar = zeros(iter_max,1);
cputimes(1) = 0;
obj(1) = (fun(x) + lambda*norm(x,1)-mo)/mo;
dis(1)=1;
iter_k = 1;
iiter_x = 0;
theta = 1;
pi = 0.5;
 mu = 0.7;
 delt = 0.99;
%% 主迭代
while iter_k <= iter_max && obj(iter_k) > opts.tol
    tic;
    %%梯度下降计算x^{k+1}
  
    x_old = x;
    z=x;
    g1 = @(x) grad(x) + lambda*y+ (x-x_old)/tau;
    g1norm=norm(g1(x),2);
    inneriter_count_x =0;%内迭代计数器
    beta = Lf+(1/tau);
    kappa = beta*tau;   
    t = (sqrt(kappa)-1)/(sqrt(kappa)+1);
    while g1norm > 1e-3   
        inneriter_count_x = inneriter_count_x+1;
        %x = x - (1/(Lf+(2/tau)))*g1(x);
        z_old = z;
        z = x - g1(x)/beta;
        x = (1+t)*z - t*z_old;
        g1norm = norm(g1(x),2)^2;
    end
    xdif = x-x_old;
    tau_old = tau;
    tau = tau_old + (tau_old*(sqrt(1+theta)) - tau_old)*rand();
 while true
    theta = tau/tau_old;
    xm = x+ theta*xdif;
    sigma = pi*tau;
    %%计算y^{k+1}
    y_old = y;
    ym = y+ sigma*lambda*xm;
    ynorm = max(1,abs(ym));
    y = ym./ynorm;
    %%判断线搜索条件
    ydif = y-y_old;
    cdt1 = sqrt(pi)*tau*norm((lambda*ydif),2);
    cdt2 = delt*norm(ydif,2);
    if cdt1 <= cdt2
     break;
    else
        tau = mu*tau;
    end
 end

    iter_k = iter_k + 1;
    iiter_x = iiter_x + inneriter_count_x;
    %%记录 CPU 时间
    elapsedTime = toc;
    cputimes(iter_k) = cputimes(iter_k - 1) + elapsedTime;
    ud = [x-x_old;y-y_old];
    uds = [x-opts.xstar;y-opts.ystar];
    dis(iter_k) = ud'*ud;
    distar(iter_k) = uds'*uds;
    obj(iter_k) = (fun(x) + lambda*norm(x,1) - mo)/mo;
end
end