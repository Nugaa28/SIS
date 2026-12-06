import { Bell, Search } from "lucide-react";

export default function Header({ title, subtitle }) {
  return (
    <header className="flex flex-wrap justify-between items-center gap-4 mb-8">
      <div>
        <p className="text-sm text-slate-500">Pages / {title}</p>
        <h1 className="text-2xl font-bold text-slate-900 mt-1">
          {title}
        </h1>
        <p className="text-sm text-slate-500 mt-1">
          {subtitle}
        </p>
      </div>

      <div className="flex items-center gap-3">
        <button className="p-2.5 bg-white border border-slate-200 rounded-xl">
          <Search size={19} />
        </button>

        <button className="p-2.5 bg-white border border-slate-200 rounded-xl">
          <Bell size={19} />
        </button>

        <div className="w-10 h-10 bg-cyan-100 text-cyan-700 rounded-full flex items-center justify-center font-bold">
          S
        </div>
      </div>
    </header>
  );
}
