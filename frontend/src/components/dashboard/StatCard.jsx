import { ArrowUpRight, ArrowDownRight } from "lucide-react";

export default function StatCard({
  title,
  value,
  change,
  positive = true,
  icon: Icon,
}) {
  return (
    <div className="bg-white border border-slate-200 rounded-2xl p-5">
      <div className="flex justify-between items-start">
        <p className="text-sm text-slate-500">{title}</p>

        {Icon && (
          <div className="p-2 bg-cyan-50 rounded-lg text-cyan-600">
            <Icon size={20} />
          </div>
        )}
      </div>

      <h2 className="text-2xl font-bold text-slate-900 mt-4">
        {value}
      </h2>

      <div className={`flex items-center gap-1 text-xs mt-3 ${
        positive ? "text-emerald-600" : "text-rose-600"
      }`}>
        {positive ? (
          <ArrowUpRight size={15} />
        ) : (
          <ArrowDownRight size={15} />
        )}

        {change}
      </div>
    </div>
  );
}
