function [obj,iter_k,iiter_x,cputimes,dis,distar] = BPDA(x0,y0,fun,grad,opts,mo,iter_max)

lambda = opts.lambda;
tau = opts.tau_bpda;
sigma = opts.sigma_bpda;
Lf = opts.Lf;
c = opts.c;
alpha = opts.alpha0;
eta = opts.eta0;
iter_k = 1;
iiter_x = 0;
x = x0;
y = y0;
obj = zeros(iter_max,1);
cputimes = zeros(iter_max,1);
dis = zeros(iter_max,1);
distar = zeros(iter_max,1);
cputimes(1) = 0;
obj(1) = (fun(x) + lambda*norm(x,1)-mo)/mo;
dis(1)=1;

while iter_k <= iter_max && obj(iter_k) > opts.tol
    tic;
    %%梯度下降计算x^{k+1} 
    x_old = x;
    z=x;
    inneriter_count_x =0;%内迭代计数器
    while true
    g1 = @(x) grad(x) + lambda*y+ (x-x_old)/tau;
    g1norm=norm(g1(x),2);
    beta = Lf+(1/tau);
    kappa = beta*tau;
    t = (sqrt(kappa)-1)/(sqrt(kappa)+1);
    while g1norm > 1e-3   
        inneriter_count_x = inneriter_count_x+1;
        z_old = z;
        z = x - g1(x)/beta;
        x = (1+t)*z - t*z_old;
        g1norm = norm(g1(x),2)^2;
    end
    %%计算y^{k+1}
    xdif = x-x_old;
    xm = x+xdif;
    y_old = y;
    ym = y+ sigma*lambda*xm;
    ynorm = max(1,abs(ym));
    y = ym./ynorm;
    ydif = y-y_old;
    cdt = (0.5/tau)*c*(xdif'*xdif) - 2*ydif'*lambda*xdif + (0.5/sigma)*c*(ydif'*ydif);

    if cdt > 0
     break;
    else
        tau = 0.5*tau;
        sigma = 0.5*sigma;
    end

    end
    iter_k = iter_k + 1;  
    iiter_x = iiter_x + inneriter_count_x;
    p = - xdif/tau + lambda*ydif;
    d = - ydif/sigma + lambda*xdif;
    pp = norm(p,2);
    dd = norm(d,2);
    if 2*pp < dd
        tau = tau*(1-alpha);
        sigma = sigma/(1-alpha);
        alpha = alpha*eta;
    elseif pp > 2*dd
        tau =tau/(1-alpha);
        sigma = sigma*(1-alpha);
        alpha = alpha*eta;
    end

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