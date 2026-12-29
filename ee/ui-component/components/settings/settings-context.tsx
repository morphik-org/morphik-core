"use client";

import React, { createContext, useContext, useState } from "react";

interface SettingsContextType {
  showSettingsView: boolean;
  setShowSettingsView: (show: boolean) => void;
  activeSettingsTab: string;
  setActiveSettingsTab: (tab: string) => void;
}

const SettingsContext = createContext<SettingsContextType | null>(null);

export function useSettingsContext() {
  const context = useContext(SettingsContext);
  if (!context) {
    throw new Error("useSettingsContext must be used within a SettingsProvider");
  }
  return context;
}

export function SettingsProvider({ children }: { children: React.ReactNode }) {
  const [showSettingsView, setShowSettingsView] = useState<boolean>(() => {
    if (typeof window === "undefined") return false;
    const onSettingsPage = window.location.pathname === "/settings";
    const manuallyHidden = sessionStorage.getItem("settingsViewManuallyHidden") === "true";
    return onSettingsPage && !manuallyHidden;
  });
  const [activeSettingsTab, setActiveSettingsTab] = useState("api-keys");

  const value = React.useMemo(
    () => ({ showSettingsView, setShowSettingsView, activeSettingsTab, setActiveSettingsTab }),
    [showSettingsView, activeSettingsTab]
  );

  return <SettingsContext.Provider value={value}>{children}</SettingsContext.Provider>;
}
