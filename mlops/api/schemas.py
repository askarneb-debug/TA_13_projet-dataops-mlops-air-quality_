"""KAN-29 : format des requetes et des reponses de l'API."""
import json
from datetime import datetime
from pathlib import Path
from typing import Annotated, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator

from preparation import HISTORIQUE_MIN

EXEMPLE = json.loads((Path(__file__).parent / "exemples" / "requete.json").read_text(encoding="utf-8"))

# Au-dela de 1000 ug/m3, KAN-25 considere la mesure comme impossible
Particules = Annotated[float | None, Field(ge=0, le=1000, allow_inf_nan=False)]


class Mesure(BaseModel):
    """Moyenne d'une heure pour une station. Une valeur absente s'ecrit null."""
    model_config = ConfigDict(extra="forbid")  # une faute de frappe dans un nom est signalee, pas ignoree

    datetime: AwareDatetime = Field(description="Heure pile avec fuseau, par exemple 2026-09-15T07:00:00Z")
    pm1: Particules = Field(description="PM1 en µg/m³")
    pm25: Particules = Field(description="PM2.5 en µg/m³")
    relativehumidity: Annotated[float | None, Field(ge=0, le=100, allow_inf_nan=False)] = Field(
        description="Humidité relative en %")
    temperature: Annotated[float | None, Field(ge=-50, le=70, allow_inf_nan=False)] = Field(
        description="Température en °C")

    @field_validator("datetime")
    @classmethod
    def heure_pile(cls, v):
        if v.minute or v.second or v.microsecond:
            raise ValueError("l'heure doit etre pile, par exemple 07:00:00")
        return v


class Requete(BaseModel):
    """Historique horaire d'une seule station. L'API calcule elle-même les variables du modèle."""
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [EXEMPLE]})

    station: str | None = Field(None, max_length=100, description="Nom libre, recopié dans la réponse")
    mesures: list[Mesure] = Field(min_length=HISTORIQUE_MIN, max_length=24 * 7,
                                  description=f"Au moins {HISTORIQUE_MIN} heures qui se suivent ; la dernière est l'heure actuelle")

    def historique(self):
        return [m.model_dump() for m in self.mesures]


class Reponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    station: str | None
    derniere_mesure: datetime
    heure_prevue: datetime = Field(description="Une heure après la dernière mesure")
    model_name: str
    model_version: int
    temps_inference_ms: float = Field(description="Durée du calcul par le modèle seul")


class ReponseAnomalie(Reponse):
    prediction: Literal["Anomalie", "Normal"]
    probabilite_anomalie: float = Field(ge=0, le=1, description="Score du modèle, non calibré")
    seuil_decision: float = Field(description="Anomalie si la probabilité atteint ce seuil")


class ReponsePm25(Reponse):
    pm25_prevu: float = Field(description="PM2.5 dans une heure, en µg/m³")
    niveau: Literal["bon", "moyen", "mauvais"] = Field(
        description="Classes de KAN-25 : bon jusqu'à 12, moyen jusqu'à 35,4, mauvais au-dessus")


class ReponseStation(ReponsePm25):
    pm25_actuel: float = Field(description="Dernière PM2.5 mesurée, en µg/m³")


class Station(BaseModel):
    location_id: int
    station: str
    nombre_mesures: int
    derniere_mesure: datetime


class EtatModele(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    disponible: bool
    model_name: str
    model_version: int | None = None
    algorithme: str | None = None
    seuil_decision: float | None = None
    variables: list[str] | None = None
    run_id: str | None = None
    charge_le: datetime | None = None
    verifie_le: datetime | None = Field(None, description="Dernière lecture de l'alias champion")
    erreur: str | None = Field(None, description="Code du problème, s'il y en a un")
    detail: str | None = None


class Sante(BaseModel):
    statut: Literal["ok"]


class Disponibilite(BaseModel):
    pret: bool
    modeles: dict[str, bool]


class Rechargement(BaseModel):
    change: dict[str, bool] = Field(description="Vrai si le modèle servi a changé")
    modeles: dict[str, EtatModele]


class Probleme(BaseModel):
    champ: str
    message: str


class Erreur(BaseModel):
    erreur: str = Field(description="Code court, pour un programme")
    detail: str = Field(description="Explication, pour une personne")
    problemes: list[Probleme] | None = None
