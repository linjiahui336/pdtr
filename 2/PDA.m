function [x,y,obj,iter_k,iiter_x,cputimes,dis,distar] = PDA(x0,y0,fun,grad,opts,mo,iter_max)
x = x0;
y = y0;

lambda = opts.lambda;
tau = opts.tau_pda;
sigma = opts.sigma_pda;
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
distar(1)=1;
beta = Lf+(1/tau);
kappa = beta*tau;
t = (sqrt(kappa)-1)/(sqrt(kappa)+1);

while iter_k <= iter_max && obj(iter_k) > opts.tol
    tic;
    %%梯度下降计算x^{k+1}
  
    x_old = x;
    z=x;
    g1 = @(x) grad(x) + lambda*y+ (x-x_old)/tau;
    g1norm=norm(g1(x),2);
    inneriter_count_x =0;%内迭代计数器
    while g1norm > 1e-3   
        inneriter_count_x = inneriter_count_x+1;
        %x = x - (1/(Lf+(2/tau)))*g1(x);
        z_old = z;
        z = x - g1(x)/beta;
        x = (1+t)*z - t*z_old;
        g1norm = norm(g1(x),2)^2;
    end
    %%计算y^{k+1}
    xm = 2*x - x_old;
    y_old = y;
    ym = y+ sigma*lambda*xm;
    ynorm = max(1,abs(ym));
    y = ym./ynorm;

    iter_k = iter_k + 1;
    iiter_x = iiter_x + inneriter_count_x;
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

